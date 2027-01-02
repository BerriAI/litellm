"""Pin ProxyLogging guardrail pipeline helpers.

Covers ``_should_use_guardrail_load_balancing``, ``_execute_guardrail_hook``,
``_execute_guardrail_with_load_balancing``, ``_process_guardrail_callback``,
``_process_prompt_template``, ``_process_guardrail_metadata``,
``_maybe_execute_pipelines``, ``_handle_pipeline_result``,
``_run_guardrail_with_metrics``, ``emit_guardrail_metrics``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterable, Iterator
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
import logging
from typing import Any, Callable, Dict, Final, List
from unittest.mock import AsyncMock, MagicMock, patch

from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

import pytest
from fastapi import HTTPException

import litellm
from litellm.exceptions import SensitiveDataRouteException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    ModifyResponseException,
    log_guardrail_information,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_to_applied_guardrails_header,
    get_logging_caching_headers,
)
from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler
from litellm.proxy.policy_engine.pipeline_executor import recorded_guardrail_information
from litellm.proxy.utils import ProxyLogging, _streamable_post_call_pipelines, stream_gated_guardrail_names
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
from litellm.caching.dual_cache import DualCache
from litellm.types.utils import CallTypes, CallTypesLiteral, LLMResponseTypes
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.proxy.policy_engine.pipeline_types import (
    GuardrailPipeline,
    PipelineStep,
)
from litellm.types.utils import TextChoices, TextCompletionResponse


@pytest.fixture(autouse=True)
def _clear_caps_cache():
    ProxyLogging._callback_capabilities_cache.clear()
    yield
    ProxyLogging._callback_capabilities_cache.clear()


# ---------------------------------------------------------------------------
# _should_use_guardrail_load_balancing
# ---------------------------------------------------------------------------


def test_should_use_guardrail_load_balancing_truth_table(proxy_logging):
    snapshot = {}
    router = route_entry_points_to_stubs(MagicMock())
    router.guardrail_list = [{"guardrail_name": "g1"}, {"guardrail_name": "g1"}]
    with patch("litellm.proxy.proxy_server.llm_router", router):
        snapshot["multiple_deployments"] = proxy_logging._should_use_guardrail_load_balancing("g1")
    router.guardrail_list = [{"guardrail_name": "g1"}]
    with patch("litellm.proxy.proxy_server.llm_router", router):
        snapshot["single_deployment"] = proxy_logging._should_use_guardrail_load_balancing("g1")
    with patch("litellm.proxy.proxy_server.llm_router", None):
        snapshot["no_router"] = proxy_logging._should_use_guardrail_load_balancing("g1")
    router.guardrail_list = [{"guardrail_name": "other"}, {"guardrail_name": "other"}]
    with patch("litellm.proxy.proxy_server.llm_router", router):
        snapshot["unmatched_name"] = proxy_logging._should_use_guardrail_load_balancing("g1")
    assert snapshot == {
        "multiple_deployments": True,
        "single_deployment": False,
        "no_router": False,
        "unmatched_name": False,
    }


def test_should_use_guardrail_load_balancing_error_on_bad_guardrail_list(proxy_logging):
    router = route_entry_points_to_stubs(MagicMock())
    router.guardrail_list = "not a list"
    with patch("litellm.proxy.proxy_server.llm_router", router):
        with pytest.raises((TypeError, AttributeError)):
            proxy_logging._should_use_guardrail_load_balancing("g1")


# ---------------------------------------------------------------------------
# _execute_guardrail_hook
# ---------------------------------------------------------------------------


def _make_guardrail():
    cb = MagicMock(spec=CustomGuardrail)
    cb.__class__ = CustomGuardrail
    cb.guardrail_name = "g"
    cb.event_hook = GuardrailEventHooks.pre_call
    cb.use_native_during_call_hook = False
    cb.async_pre_call_hook = AsyncMock(return_value={"a": 1, "b": 2, "c": 3})
    cb.async_moderation_hook = AsyncMock(return_value={"x": 1, "y": 2, "z": 3})
    cb.async_post_call_success_hook = AsyncMock(return_value={"p": 1, "q": 2, "r": 3})
    return cb


@pytest.mark.asyncio
async def test_execute_guardrail_hook_pre_call(proxy_logging, make_user_api_key_auth):
    cb = _make_guardrail()
    out = await proxy_logging._execute_guardrail_hook(
        callback=cb,
        hook_type="pre_call",
        data={"model": "m"},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )
    assert out == {"a": 1, "b": 2, "c": 3}


@pytest.mark.asyncio
async def test_execute_guardrail_hook_during_call(proxy_logging, make_user_api_key_auth):
    cb = _make_guardrail()
    out = await proxy_logging._execute_guardrail_hook(
        callback=cb,
        hook_type="during_call",
        data={"model": "m"},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )
    assert out == {"x": 1, "y": 2, "z": 3}


@pytest.mark.asyncio
async def test_execute_guardrail_hook_post_call(proxy_logging, make_user_api_key_auth):
    cb = _make_guardrail()
    out = await proxy_logging._execute_guardrail_hook(
        callback=cb,
        hook_type="post_call",
        data={"model": "m"},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
        response={"original": True},
    )
    assert out == {"p": 1, "q": 2, "r": 3}


@pytest.mark.asyncio
async def test_execute_guardrail_hook_unknown_hook_type_raises(proxy_logging, make_user_api_key_auth):
    cb = _make_guardrail()
    with pytest.raises(ValueError, match="Unknown hook_type"):
        await proxy_logging._execute_guardrail_hook(
            callback=cb,
            hook_type="weird",  # type: ignore[arg-type]
            data={},
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
        )


# ---------------------------------------------------------------------------
# _execute_guardrail_with_load_balancing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_guardrail_with_load_balancing_routes_through_router(proxy_logging, make_user_api_key_auth):
    cb = _make_guardrail()
    router = route_entry_points_to_stubs(MagicMock())
    router.get_available_guardrail = MagicMock(return_value={"callback": cb})
    with patch("litellm.proxy.proxy_server.llm_router", router):
        out = await proxy_logging._execute_guardrail_with_load_balancing(
            guardrail_name="g",
            hook_type="pre_call",
            data={"model": "m"},
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
        )
    assert out == {"a": 1, "b": 2, "c": 3}


@pytest.mark.asyncio
async def test_execute_guardrail_with_load_balancing_router_none_raises(proxy_logging, make_user_api_key_auth):
    with patch("litellm.proxy.proxy_server.llm_router", None):
        with pytest.raises(ValueError, match="Router not initialized"):
            await proxy_logging._execute_guardrail_with_load_balancing(
                guardrail_name="g",
                hook_type="pre_call",
                data={},
                user_api_key_dict=make_user_api_key_auth(),
                call_type="completion",
            )


@pytest.mark.asyncio
async def test_execute_guardrail_with_load_balancing_no_callback_raises(proxy_logging, make_user_api_key_auth):
    router = route_entry_points_to_stubs(MagicMock())
    router.get_available_guardrail = MagicMock(return_value={"callback": None})
    with patch("litellm.proxy.proxy_server.llm_router", router):
        with pytest.raises(ValueError, match="No callback found"):
            await proxy_logging._execute_guardrail_with_load_balancing(
                guardrail_name="g",
                hook_type="pre_call",
                data={},
                user_api_key_dict=make_user_api_key_auth(),
                call_type="completion",
            )


# ---------------------------------------------------------------------------
# _process_guardrail_callback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_guardrail_callback_skipped_when_should_run_false(proxy_logging, make_user_api_key_auth):
    cb = _make_guardrail()
    cb.should_run_guardrail = MagicMock(return_value=False)
    out = await proxy_logging._process_guardrail_callback(
        callback=cb,
        data={"model": "m"},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
        event_type=GuardrailEventHooks.pre_call,
    )
    assert out is None


@pytest.mark.asyncio
async def test_process_guardrail_callback_returns_data_on_success(proxy_logging, make_user_api_key_auth, monkeypatch):
    cb = _make_guardrail()
    cb.should_run_guardrail = MagicMock(return_value=True)
    proxy_logging._should_use_guardrail_load_balancing = MagicMock(return_value=False)
    out = await proxy_logging._process_guardrail_callback(
        callback=cb,
        data={"model": "m", "messages": [{"role": "user"}], "temperature": 0.1},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
        event_type=GuardrailEventHooks.pre_call,
    )
    assert out == {"a": 1, "b": 2, "c": 3}


@pytest.mark.asyncio
async def test_process_guardrail_callback_enriches_and_reraises_http_exception(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    cb = _make_guardrail()
    cb.should_run_guardrail = MagicMock(return_value=True)
    detail = {"error": "blocked"}
    cb.async_pre_call_hook = AsyncMock(side_effect=HTTPException(status_code=400, detail=detail))
    cb.event_hook = "pre_call"
    proxy_logging._should_use_guardrail_load_balancing = MagicMock(return_value=False)

    with pytest.raises(HTTPException):
        await proxy_logging._process_guardrail_callback(
            callback=cb,
            data={"model": "m"},
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
            event_type=GuardrailEventHooks.pre_call,
        )
    assert detail["guardrail_name"] == "g"


# ---------------------------------------------------------------------------
# _process_guardrail_metadata
# ---------------------------------------------------------------------------


def test_process_guardrail_metadata_calls_header_helper(proxy_logging, monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [CustomGuardrail(guardrail_name="g1"), CustomGuardrail(guardrail_name="g2")])
    calls: List[Dict[str, Any]] = []

    def fake_add(request_data, guardrail_name):
        calls.append({"data": request_data, "name": guardrail_name})

    from litellm.proxy.common_utils import callback_utils

    monkeypatch.setattr(callback_utils, "add_guardrail_to_applied_guardrails_header", fake_add)
    data = {"metadata": {"guardrails": ["g1", "g2"]}}
    proxy_logging._process_guardrail_metadata(data)
    snapshot = {
        "call_count": len(calls),
        "first_name": calls[0]["name"],
        "second_name": calls[1]["name"],
        "data_passed_is_input": all(c["data"] is data for c in calls),
    }
    assert snapshot == {
        "call_count": 2,
        "first_name": "g1",
        "second_name": "g2",
        "data_passed_is_input": True,
    }


def test_process_guardrail_metadata_skips_already_applied(proxy_logging, monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [CustomGuardrail(guardrail_name="g1"), CustomGuardrail(guardrail_name="g2")])
    calls: List[str] = []

    def fake_add(request_data, guardrail_name):
        calls.append(guardrail_name)

    from litellm.proxy.common_utils import callback_utils

    monkeypatch.setattr(callback_utils, "add_guardrail_to_applied_guardrails_header", fake_add)
    data = {"metadata": {"guardrails": ["g1", "g2"], "applied_guardrails": ["g1"]}}
    proxy_logging._process_guardrail_metadata(data)
    assert calls == ["g2"]


def test_process_guardrail_metadata_no_metadata_is_noop(proxy_logging, monkeypatch):
    from litellm.proxy.common_utils import callback_utils

    monkeypatch.setattr(
        callback_utils,
        "add_guardrail_to_applied_guardrails_header",
        MagicMock(side_effect=AssertionError("should not be called")),
    )
    proxy_logging._process_guardrail_metadata({})


def test_process_guardrail_metadata_invalid_data_raises(proxy_logging):
    with pytest.raises(AttributeError):
        proxy_logging._process_guardrail_metadata(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _maybe_execute_pipelines
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_maybe_execute_pipelines_no_pipelines_returns_data(proxy_logging, make_user_api_key_auth):
    data = {"messages": [{"role": "user"}], "model": "m", "temperature": 0.1}
    out, replacement = await proxy_logging._maybe_execute_pipelines(
        data=data,
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
        event_hook="pre_call",
    )
    assert out == {"messages": [{"role": "user"}], "model": "m", "temperature": 0.1}
    assert replacement is None


@pytest.mark.asyncio
async def test_maybe_execute_pipelines_skips_pipelines_with_other_mode(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    pipeline = MagicMock()
    pipeline.mode = "post_call"  # not pre_call
    data = {"metadata": {"_guardrail_pipelines": [("p1", pipeline)]}, "model": "m", "messages": []}
    executed = MagicMock()
    monkeypatch.setattr("litellm.proxy.policy_engine.pipeline_executor.PipelineExecutor.execute_steps", executed)
    out, replacement = await proxy_logging._maybe_execute_pipelines(
        data=data,
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
        event_hook="pre_call",
    )
    executed.assert_not_called()
    assert out is data
    assert replacement is None


@pytest.mark.parametrize(
    ("policy_state_key", "caller_metadata_key", "call_type"),
    [
        ("litellm_metadata", "metadata", "anthropic_messages"),
        ("metadata", "litellm_metadata", "completion"),
    ],
)
@pytest.mark.asyncio
async def test_maybe_execute_pipelines_finds_policy_state_when_caller_sends_own_metadata(
    proxy_logging, make_user_api_key_auth, monkeypatch, policy_state_key, caller_metadata_key, call_type
):
    """The route picks the bucket the policy engine writes to (``litellm_metadata`` on
    /v1/messages, ``metadata`` on chat completions), and the caller can populate the other
    one, e.g. Claude Code sending ``metadata.user_id``. The pipeline must still run and block."""

    class BlockingGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            raise HTTPException(status_code=400, detail={"error": "blocked by pipeline"})

    monkeypatch.setattr(litellm, "callbacks", [BlockingGuardrail(guardrail_name="gr-1")])
    pipeline = GuardrailPipeline(mode="pre_call", steps=[PipelineStep(guardrail="gr-1", on_fail="block")])
    data = {
        caller_metadata_key: {"user_id": "user_abc"},
        policy_state_key: {"_guardrail_pipelines": [("policy-1", pipeline)]},
        "messages": [],
        "model": "m",
    }

    with pytest.raises(HTTPException) as exc_info:
        await proxy_logging._maybe_execute_pipelines(
            data=data,
            user_api_key_dict=make_user_api_key_auth(),
            call_type=call_type,
            event_hook="pre_call",
        )
    assert exc_info.value.detail["error"] == "blocked by pipeline"
    assert exc_info.value.detail["guardrail_name"] == "gr-1"


@pytest.mark.asyncio
async def test_maybe_execute_pipelines_blocks_on_block_terminal_action_raises(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    pipeline = MagicMock()
    pipeline.mode = "pre_call"
    pipeline.steps = []
    fake_result = MagicMock()
    fake_result.terminal_action = "block"
    fake_result.step_results = []
    fake_result.original_exception = None
    data = {"metadata": {"_guardrail_pipelines": [("policy-1", pipeline)]}, "messages": [], "model": "m"}

    async def fake_execute_steps(**kwargs):
        return fake_result

    monkeypatch.setattr(
        "litellm.proxy.policy_engine.pipeline_executor.PipelineExecutor.execute_steps",
        fake_execute_steps,
    )
    with pytest.raises(HTTPException):
        await proxy_logging._maybe_execute_pipelines(
            data=data,
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
            event_hook="pre_call",
        )


@pytest.mark.asyncio
async def test_maybe_execute_pipelines_reraises_original_guardrail_exception(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A policy-wrapped guardrail block must surface the guardrail's own
    exception verbatim, identical to the direct-attachment path."""
    pipeline = MagicMock()
    pipeline.mode = "pre_call"
    pipeline.steps = []
    original = HTTPException(
        status_code=400,
        detail={"error": "Violated OpenAI moderation policy", "moderation_result": {"x": 1}},
    )
    fake_result = MagicMock()
    fake_result.terminal_action = "block"
    fake_result.step_results = []
    fake_result.original_exception = original
    data = {"metadata": {"_guardrail_pipelines": [("policy-1", pipeline)]}, "messages": [], "model": "m"}

    async def fake_execute_steps(**kwargs):
        return fake_result

    monkeypatch.setattr(
        "litellm.proxy.policy_engine.pipeline_executor.PipelineExecutor.execute_steps",
        fake_execute_steps,
    )
    with pytest.raises(HTTPException) as info:
        await proxy_logging._maybe_execute_pipelines(
            data=data,
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
            event_hook="pre_call",
        )
    assert info.value is original


# ---------------------------------------------------------------------------
# _handle_pipeline_result
# ---------------------------------------------------------------------------


def test_handle_pipeline_result_allow_with_modifications():
    data = {"a": 1}
    result = MagicMock()
    result.terminal_action = "allow"
    result.modified_data = {"b": 2, "c": 3}
    out = ProxyLogging._handle_pipeline_result(result=result, data=data, policy_name="p")
    assert out == {"a": 1, "b": 2, "c": 3}


def test_handle_pipeline_result_block_falls_back_to_generic_when_no_exception():
    result = MagicMock()
    result.terminal_action = "block"
    result.step_results = []
    result.original_exception = None
    with pytest.raises(HTTPException) as info:
        ProxyLogging._handle_pipeline_result(result=result, data={"model": "m"}, policy_name="p")
    detail = info.value.detail
    snapshot = {
        "is_dict": isinstance(detail, dict),
        "error_type": detail["error"]["type"],
        "policy": detail["error"]["pipeline_context"]["policy"],
    }
    assert snapshot == {
        "is_dict": True,
        "error_type": "guardrail_pipeline_error",
        "policy": "p",
    }


def test_handle_pipeline_result_block_reraises_original_guardrail_exception():
    """The policy path must re-raise the guardrail's own exception untouched,
    not wrap it in a generic ``guardrail_pipeline_error``; this is what makes
    the response and trace span identical to the direct-attachment path."""
    original = HTTPException(
        status_code=400,
        detail={
            "error": "Violated OpenAI moderation policy",
            "moderation_result": {"violated_categories": ["harassment"]},
        },
    )
    result = MagicMock()
    result.terminal_action = "block"
    result.step_results = []
    result.original_exception = original
    with pytest.raises(HTTPException) as info:
        ProxyLogging._handle_pipeline_result(result=result, data={"model": "m"}, policy_name="p")
    assert info.value is original
    assert info.value.detail == {
        "error": "Violated OpenAI moderation policy",
        "moderation_result": {"violated_categories": ["harassment"]},
    }


def test_handle_pipeline_result_block_enriches_with_guardrail_name_and_mode():
    """The re-raised exception must gain the blocking guardrail's name and mode,
    matching the enrichment the direct-attachment path applies."""
    cb = _make_guardrail()  # guardrail_name="g", event_hook=pre_call
    original = HTTPException(status_code=400, detail={"error": "blocked"})
    result = MagicMock()
    result.terminal_action = "block"
    result.step_results = [MagicMock(guardrail_name="g")]
    result.original_exception = original

    data: dict[str, object] = {"model": "m"}
    saved = litellm.callbacks
    litellm.callbacks = [cb]
    try:
        with pytest.raises(HTTPException) as info:
            ProxyLogging._handle_pipeline_result(result=result, data=data, policy_name="p")
    finally:
        litellm.callbacks = saved

    assert info.value is original
    assert info.value.detail["guardrail_name"] == "g"
    assert info.value.detail["guardrail_mode"] == GuardrailEventHooks.pre_call
    assert data["metadata"] == {"applied_guardrails": ["g"]}


def test_handle_pipeline_result_block_does_not_reraise_sensitive_data_route():
    """A step configured to block must enforce the block even when the guardrail
    raised a reroute exception; re-raising it verbatim would route the request to
    an alternate model instead of blocking, bypassing the configured policy."""
    original = SensitiveDataRouteException(
        route_to_model="on-prem-model",
        session_id="sess-1",
        guardrail_name="pii-router",
    )
    cb = _make_guardrail()
    cb.guardrail_name = "pii-router"
    result = MagicMock()
    result.terminal_action = "block"
    result.step_results = [MagicMock(guardrail_name="pii-router")]
    result.original_exception = original
    data: dict[str, object] = {"model": "m"}
    saved = litellm.callbacks
    litellm.callbacks = [cb]
    try:
        with pytest.raises(HTTPException) as info:
            ProxyLogging._handle_pipeline_result(result=result, data=data, policy_name="p")
    finally:
        litellm.callbacks = saved
    assert info.value.status_code == 400
    assert info.value.detail["error"]["type"] == "guardrail_pipeline_error"
    assert data["metadata"] == {"applied_guardrails": ["pii-router"]}


def test_handle_pipeline_result_block_does_not_reraise_modify_response():
    """A step configured to block must enforce the block even when the guardrail
    raised a passthrough/modify-response exception; re-raising it verbatim would
    return the guardrail's synthetic response instead of blocking."""
    original = ModifyResponseException(
        message="redacted",
        model="m",
        request_data={"model": "m"},
        guardrail_name="masker",
    )
    cb = _make_guardrail()
    cb.guardrail_name = "masker"
    result = MagicMock()
    result.terminal_action = "block"
    result.step_results = [MagicMock(guardrail_name="masker")]
    result.original_exception = original
    data: dict[str, object] = {"model": "m"}
    saved = litellm.callbacks
    litellm.callbacks = [cb]
    try:
        with pytest.raises(HTTPException) as info:
            ProxyLogging._handle_pipeline_result(result=result, data=data, policy_name="p")
    finally:
        litellm.callbacks = saved
    assert info.value.status_code == 400
    assert info.value.detail["error"]["type"] == "guardrail_pipeline_error"
    assert data["metadata"] == {"applied_guardrails": ["masker"]}


def test_handle_pipeline_result_modify_response_raises_modify_exception():
    result = MagicMock()
    result.terminal_action = "modify_response"
    result.modify_response_message = "filtered"
    with pytest.raises(ModifyResponseException):
        ProxyLogging._handle_pipeline_result(result=result, data={"model": "m"}, policy_name="p")


def test_handle_pipeline_result_unknown_action_returns_data():
    data = {"a": 1, "b": 2, "c": 3}
    result = MagicMock()
    result.terminal_action = "something_else"
    assert ProxyLogging._handle_pipeline_result(result=result, data=data, policy_name="p") is data


# ---------------------------------------------------------------------------
# _run_guardrail_with_metrics
# ---------------------------------------------------------------------------


def _prometheus_callback() -> MagicMock:
    """Stand-in PrometheusLogger that records ``_record_guardrail_metrics`` calls.

    ``MagicMock(spec=PrometheusLogger)`` passes the ``isinstance`` check inside
    ``emit_guardrail_metrics`` while letting us capture the recorded labels.
    """
    return MagicMock(spec=PrometheusLogger)


@pytest.mark.asyncio
async def test_run_guardrail_with_metrics_passes_result_and_records_success(monkeypatch):
    async def task():
        return {"a": 1, "b": 2, "c": 3}

    prom = _prometheus_callback()
    monkeypatch.setattr(litellm, "callbacks", [prom])

    out = await ProxyLogging._run_guardrail_with_metrics(
        callback=MagicMock(guardrail_name="g"), coro=task(), hook_type="during_call", request_data={}
    )

    assert out == {"a": 1, "b": 2, "c": 3}
    recorded = prom._record_guardrail_metrics.call_args.kwargs
    assert recorded["guardrail_name"] == "g"
    assert recorded["status"] == "success"
    assert recorded["error_type"] is None
    assert recorded["hook_type"] == "during_call"
    assert recorded["latency_seconds"] >= 0


@pytest.mark.asyncio
async def test_run_guardrail_with_metrics_records_error_and_enriches(monkeypatch):
    detail = {"error": "blocked"}

    async def task():
        raise HTTPException(status_code=400, detail=detail)

    cb = MagicMock()
    cb.guardrail_name = "presidio"
    cb.event_hook = "pre_call"
    prom = _prometheus_callback()
    monkeypatch.setattr(litellm, "callbacks", [prom])

    with pytest.raises(HTTPException):
        await ProxyLogging._run_guardrail_with_metrics(callback=cb, coro=task(), hook_type="post_call", request_data={})

    assert detail["guardrail_name"] == "presidio"
    recorded = prom._record_guardrail_metrics.call_args.kwargs
    assert recorded["status"] == "error"
    assert recorded["error_type"] == "HTTPException"
    assert recorded["hook_type"] == "post_call"


# ---------------------------------------------------------------------------
# during_call / post_call phases emit the latency metric (LIT-3999 regression)
# ---------------------------------------------------------------------------


def _moderation_guardrail() -> MagicMock:
    cb = MagicMock(spec=CustomGuardrail)
    cb.__class__ = CustomGuardrail
    cb.guardrail_name = "g"
    cb.event_hook = GuardrailEventHooks.during_call
    cb.use_native_during_call_hook = False
    cb.should_run_guardrail = MagicMock(return_value=True)
    cb.async_moderation_hook = AsyncMock(return_value=None)
    cb.async_post_call_success_hook = AsyncMock(return_value=None)
    cb.post_call_already_checked = MagicMock(return_value=False)
    cb.run_in_parallel = False
    return cb


@pytest.mark.asyncio
async def test_during_call_hook_records_latency_metric(proxy_logging, make_user_api_key_auth, monkeypatch):
    cb = _moderation_guardrail()
    prom = _prometheus_callback()
    monkeypatch.setattr(litellm, "callbacks", [prom, cb])

    await proxy_logging.during_call_hook(
        data={"model": "m"},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )

    cb.async_moderation_hook.assert_awaited_once()
    recorded = prom._record_guardrail_metrics.call_args.kwargs
    assert recorded["hook_type"] == "during_call"
    assert recorded["guardrail_name"] == "g"
    assert recorded["status"] == "success"


class _RecordingApplyGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str, applied: list[str]) -> None:
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook=GuardrailEventHooks.during_call,
            default_on=True,
        )
        self._applied = applied

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        await asyncio.sleep(0)
        self._applied.append(self.guardrail_name or "")
        return inputs


@pytest.mark.asyncio
async def test_during_call_hook_runs_every_unified_guardrail(proxy_logging, make_user_api_key_auth, monkeypatch):
    applied: list[str] = []
    guardrails = [_RecordingApplyGuardrail(f"judge-{i}", applied) for i in range(3)]
    monkeypatch.setattr(litellm, "callbacks", guardrails)

    await proxy_logging.during_call_hook(
        data={"model": "m", "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )

    assert sorted(applied) == ["judge-0", "judge-1", "judge-2"]


@pytest.mark.asyncio
async def test_post_call_success_hook_records_latency_metric(proxy_logging, make_user_api_key_auth, monkeypatch):
    cb = _moderation_guardrail()
    prom = _prometheus_callback()
    monkeypatch.setattr(litellm, "callbacks", [prom, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    await proxy_logging.post_call_success_hook(
        data={"model": "m"},
        response=litellm.ModelResponse(),
        user_api_key_dict=make_user_api_key_auth(),
    )

    cb.async_post_call_success_hook.assert_awaited_once()
    recorded = prom._record_guardrail_metrics.call_args.kwargs
    assert recorded["hook_type"] == "post_call"
    assert recorded["guardrail_name"] == "g"
    assert recorded["status"] == "success"


# ---------------------------------------------------------------------------
# _process_prompt_template
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_prompt_template_no_op_when_no_prompt_spec(proxy_logging, monkeypatch):
    from litellm.proxy.prompts import prompt_registry

    monkeypatch.setattr(prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "resolve_prompt_spec", lambda *a, **kw: None)
    data: Dict[str, Any] = {"messages": [{"role": "user"}], "model": "m", "temperature": 0.1}
    await proxy_logging._process_prompt_template(
        data=data,
        litellm_logging_obj=MagicMock(),
        prompt_id="some-id",
        prompt_version=1,
        call_type="completion",
    )
    assert data == {"messages": [{"role": "user"}], "model": "m", "temperature": 0.1}


@pytest.mark.asyncio
async def test_process_prompt_template_applies_when_spec_resolves(proxy_logging, monkeypatch):
    from litellm.proxy.prompts import prompt_registry

    custom_logger = MagicMock()
    prompt_spec = MagicMock()
    prompt_spec.litellm_params = MagicMock(prompt_id="resolved-id")

    monkeypatch.setattr(
        prompt_registry.IN_MEMORY_PROMPT_REGISTRY,
        "get_prompt_callback_for_prompt",
        lambda *a, **kw: custom_logger,
    )
    monkeypatch.setattr(prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "resolve_prompt_spec", lambda *a, **kw: prompt_spec)

    logging_obj = MagicMock()
    logging_obj.async_get_chat_completion_prompt = AsyncMock(
        return_value=(
            "model-out",
            [{"role": "user", "content": "rendered"}],
            {"temperature": 0.5, "top_p": 1},
        )
    )
    data: Dict[str, Any] = {
        "messages": [{"role": "user", "content": "orig"}],
        "model": "m",
        "prompt_id": "x",
    }
    await proxy_logging._process_prompt_template(
        data=data,
        litellm_logging_obj=logging_obj,
        prompt_id="x",
        prompt_version=None,
        call_type="completion",
    )
    snapshot = {
        "model": data["model"],
        "messages": data["messages"],
        "temperature": data["temperature"],
        "top_p": data["top_p"],
    }
    assert snapshot == {
        "model": "model-out",
        "messages": [{"role": "user", "content": "rendered"}],
        "temperature": 0.5,
        "top_p": 1,
    }


@pytest.mark.asyncio
async def test_process_prompt_template_async_get_prompt_error_raises(proxy_logging, monkeypatch):
    from litellm.proxy.prompts import prompt_registry

    custom_logger = MagicMock()
    prompt_spec = MagicMock()
    prompt_spec.litellm_params = MagicMock(prompt_id="x")
    monkeypatch.setattr(
        prompt_registry.IN_MEMORY_PROMPT_REGISTRY,
        "get_prompt_callback_for_prompt",
        lambda *a, **kw: custom_logger,
    )
    monkeypatch.setattr(prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "resolve_prompt_spec", lambda *a, **kw: prompt_spec)
    logging_obj = MagicMock()
    logging_obj.async_get_chat_completion_prompt = AsyncMock(side_effect=RuntimeError("bad prompt"))
    with pytest.raises(RuntimeError):
        await proxy_logging._process_prompt_template(
            data={"messages": [], "model": "m", "prompt_id": "x"},
            litellm_logging_obj=logging_obj,
            prompt_id="x",
            prompt_version=None,
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_process_prompt_template_resolves_the_requested_environment(proxy_logging, monkeypatch):
    from litellm.proxy.prompts import prompt_registry

    prompt_spec = MagicMock()
    prompt_spec.litellm_params = MagicMock(prompt_id="greeting")
    resolve_calls: list[dict] = []

    def fake_resolve(prompt_id, version=None, environment=None):
        resolve_calls.append({"prompt_id": prompt_id, "version": version, "environment": environment})
        return prompt_spec

    monkeypatch.setattr(prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "resolve_prompt_spec", fake_resolve)
    monkeypatch.setattr(
        prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "get_prompt_callback_for_prompt", lambda *a, **kw: MagicMock()
    )
    logging_obj = MagicMock()
    logging_obj.async_get_chat_completion_prompt = AsyncMock(
        return_value=("m", [{"role": "user", "content": "rendered"}], {})
    )
    data: Dict[str, Any] = {
        "messages": [{"role": "user", "content": "orig"}],
        "model": "m",
        "prompt_id": "greeting",
        "prompt_version": 1,
        "prompt_environment": "development",
    }
    await proxy_logging._process_prompt_template(
        data=data,
        litellm_logging_obj=logging_obj,
        prompt_id="greeting",
        prompt_version=1,
        call_type="completion",
    )

    assert resolve_calls == [{"prompt_id": "greeting", "version": 1, "environment": "development"}]
    assert "prompt_environment" not in data
    assert "prompt_id" not in data
    assert data["messages"] == [{"role": "user", "content": "rendered"}]


@pytest.mark.asyncio
async def test_pre_call_hook_matches_a_prompt_version_sent_as_a_json_string(proxy_logging, monkeypatch):
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.prompts import prompt_registry

    prompt_spec = MagicMock()
    prompt_spec.litellm_params = MagicMock(prompt_id="greeting")
    resolve_calls: list[dict] = []

    def fake_resolve(prompt_id, version=None, environment=None):
        resolve_calls.append({"prompt_id": prompt_id, "version": version, "environment": environment})
        return prompt_spec

    monkeypatch.setattr(prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "resolve_prompt_spec", fake_resolve)
    monkeypatch.setattr(
        prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "get_prompt_callback_for_prompt", lambda *a, **kw: MagicMock()
    )
    logging_obj = MagicMock()
    logging_obj.async_get_chat_completion_prompt = AsyncMock(
        return_value=("m", [{"role": "user", "content": "rendered"}], {})
    )
    data: Dict[str, Any] = {
        "messages": [{"role": "user", "content": "orig"}],
        "model": "m",
        "prompt_id": "greeting",
        "prompt_version": "2",
        "litellm_logging_obj": logging_obj,
    }

    result = await proxy_logging.pre_call_hook(user_api_key_dict=UserAPIKeyAuth(), data=data, call_type="completion")

    assert resolve_calls == [{"prompt_id": "greeting", "version": 2, "environment": None}]
    assert result["messages"] == [{"role": "user", "content": "rendered"}]


@pytest.mark.asyncio
async def test_process_prompt_template_aresponses_swaps_model_and_merges_input(proxy_logging, monkeypatch):
    from litellm.proxy.prompts import prompt_registry

    custom_logger = MagicMock()
    prompt_spec = MagicMock()
    prompt_spec.litellm_params = MagicMock(prompt_id="resolved-id")
    monkeypatch.setattr(
        prompt_registry.IN_MEMORY_PROMPT_REGISTRY,
        "get_prompt_callback_for_prompt",
        lambda *a, **kw: custom_logger,
    )
    monkeypatch.setattr(prompt_registry.IN_MEMORY_PROMPT_REGISTRY, "resolve_prompt_spec", lambda *a, **kw: prompt_spec)

    logging_obj = MagicMock()
    logging_obj.async_get_chat_completion_prompt = AsyncMock(
        return_value=(
            "gpt-4o-mini",
            [
                {"role": "user", "content": "You are a pirate."},
                {"role": "user", "content": "Who are you?"},
            ],
            {},
        )
    )
    data: dict[str, object] = {"input": "Who are you?", "model": "anthropic-haiku-4-5", "prompt_id": "x"}
    await proxy_logging._process_prompt_template(
        data=data,
        litellm_logging_obj=logging_obj,
        prompt_id="x",
        prompt_version=None,
        call_type="aresponses",
    )
    assert data["model"] == "gpt-4o-mini"
    assert data["input"] == [
        {"role": "user", "content": "You are a pirate."},
        {"role": "user", "content": "Who are you?"},
    ]
    assert "messages" not in data
    assert "prompt_id" not in data
    hook_kwargs = logging_obj.async_get_chat_completion_prompt.await_args.kwargs
    assert hook_kwargs["messages"] == [{"role": "user", "content": "Who are you?"}]
    assert hook_kwargs["prompt_spec"] is prompt_spec


# ---------------------------------------------------------------------------
# post_call pipeline execution (LIT-6410)
# ---------------------------------------------------------------------------


def _post_call_pipeline_data(
    guardrail: str = "gr-post", step: PipelineStep | None = None, **extra: Any
) -> Dict[str, Any]:
    pipeline = GuardrailPipeline(
        mode="post_call",
        steps=[step or PipelineStep(guardrail=guardrail, on_pass="allow", on_fail="block")],
    )
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "_guardrail_pipelines": [("response-governance", pipeline)],
            "_pipeline_managed_guardrails": {guardrail},
            "policy_sources": {"response-governance": "model:m"},
        },
        **extra,
    }


@pytest.mark.asyncio
async def test_post_call_success_hook_runs_post_call_pipeline_and_reraises_block(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}

    class OutputBlockingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["response"] = response
            raise HTTPException(status_code=400, detail={"error": "output blocked"})

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [OutputBlockingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()
    response = litellm.ModelResponse()

    with pytest.raises(HTTPException) as info:
        await proxy_logging.post_call_success_hook(
            data=data, response=response, user_api_key_dict=make_user_api_key_auth()
        )

    assert info.value.detail["error"] == "output blocked"
    assert seen["response"] is response


@pytest.mark.asyncio
async def test_post_call_pipeline_pass_runs_once_and_leaves_request_data_untouched(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {"count": 0}

    class RecordingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["count"] += 1
            seen["response"] = response
            return None

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [RecordingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()
    response = litellm.ModelResponse()

    out = await proxy_logging.post_call_success_hook(
        data=data, response=response, user_api_key_dict=make_user_api_key_auth()
    )

    assert out is response
    assert seen["response"] is response
    assert seen["count"] == 1
    assert "response" not in data
    assert "guardrails" not in data["metadata"]


@pytest.mark.asyncio
async def test_post_call_pipeline_managed_default_on_guardrail_runs_exactly_once(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {"count": 0}

    class CountingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["count"] += 1
            return None

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [CountingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=True)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()

    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert seen["count"] == 1


@pytest.mark.asyncio
async def test_post_call_hook_still_runs_guardrail_managed_only_by_pre_call_pipeline(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {"count": 0}

    class DualStageGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["count"] += 1
            return None

    pre_call_pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="gr-dual", on_pass="allow", on_fail="block")],
    )
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [DualStageGuardrail(guardrail_name="gr-dual", event_hook=["pre_call", "post_call"], default_on=True)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "_guardrail_pipelines": [("request-governance", pre_call_pipeline)],
            "_pipeline_managed_guardrails": {"gr-dual"},
        },
    }

    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert seen["count"] == 1


@pytest.mark.asyncio
async def test_pre_call_hook_still_runs_guardrail_managed_only_by_post_call_pipeline(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {"count": 0}

    class DualStageGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen["count"] += 1
            return data

    post_call_pipeline = GuardrailPipeline(
        mode="post_call",
        steps=[PipelineStep(guardrail="gr-dual", on_pass="allow", on_fail="block")],
    )
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [DualStageGuardrail(guardrail_name="gr-dual", event_hook=["pre_call", "post_call"], default_on=True)],
    )
    data = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "_guardrail_pipelines": [("response-governance", post_call_pipeline)],
            "_pipeline_managed_guardrails": {"gr-dual"},
        },
    }

    await proxy_logging.pre_call_hook(user_api_key_dict=make_user_api_key_auth(), data=data, call_type="completion")

    assert seen["count"] == 1


class _PipelineStepGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str, event_hook: str | list[str]) -> None:
        super().__init__(guardrail_name=guardrail_name, event_hook=event_hook, default_on=False)
        self.calls = 0

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        self.calls += 1
        return data

    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> None:
        self.calls += 1


def _two_step_pipeline_data(
    mode: str, first_on_pass: str, first_on_fail: str = "block", second_on_fail: str = "block"
) -> dict[str, object]:
    pipeline: Final = GuardrailPipeline(
        mode=mode,
        steps=[
            PipelineStep(guardrail="first", on_pass=first_on_pass, on_fail=first_on_fail),
            PipelineStep(guardrail="second", on_pass="next", on_fail=second_on_fail),
        ],
    )
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "guardrails": ["first", "second"],
            "_guardrail_pipelines": [("governance", pipeline)],
            "_pipeline_managed_guardrails": {"first", "second"},
        },
    }


def _logging_obj(*, log_parked: bool, call_type: str = "acompletion") -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="m",
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=None,
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.defer_async_logging = True
    logging_obj.enqueue_deferred_logging = (lambda: None) if log_parked else None
    return logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_on_pass", "expected_calls", "expected_header"),
    [("allow", (1, 0), ["first"]), ("next", (1, 1), ["first", "second"])],
)
async def test_pre_call_hook_names_only_the_pre_call_pipeline_steps_that_ran(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    first_on_pass: str,
    expected_calls: tuple[int, int],
    expected_header: list[str],
) -> None:
    first: Final = _PipelineStepGuardrail("first", "pre_call")
    second: Final = _PipelineStepGuardrail("second", "pre_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", first_on_pass),
        call_type="completion",
    )

    assert (first.calls, second.calls) == expected_calls
    assert result["metadata"]["applied_guardrails"] == expected_header


@pytest.mark.asyncio
async def test_pre_call_hook_names_a_skipped_step_whose_guardrail_also_runs_outside_the_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "pre_call")
    second: Final = _PipelineStepGuardrail("second", ["pre_call", "post_call"])
    monkeypatch.setattr(litellm, "callbacks", [first, second])

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "allow"),
        call_type="completion",
    )

    assert (first.calls, second.calls) == (1, 0)
    assert result["metadata"]["applied_guardrails"] == ["first", "second"]


class _RaisingPipelineStepGuardrail(_PipelineStepGuardrail):
    def __init__(self, guardrail_name: str, error: Exception) -> None:
        super().__init__(guardrail_name, "pre_call")
        self.error = error

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        self.calls += 1
        raise self.error


_PIPELINE_STEP_ERRORS: Final = (
    pytest.param(HTTPException(status_code=400, detail="flagged"), id="flagged"),
    pytest.param(RuntimeError("vendor unreachable"), id="errored"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", _PIPELINE_STEP_ERRORS)
async def test_pre_call_hook_names_a_step_that_raised_before_the_pipeline_moved_on(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    first: Final = _RaisingPipelineStepGuardrail("first", error)
    second: Final = _PipelineStepGuardrail("second", "pre_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "next", first_on_fail="next"),
        call_type="completion",
    )

    assert (first.calls, second.calls) == (1, 1)
    assert result["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", _PIPELINE_STEP_ERRORS)
async def test_deployment_hook_still_runs_a_pipeline_step_that_raised(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    first: Final = _RaisingPipelineStepGuardrail("first", error)
    second: Final = _PipelineStepGuardrail("second", "pre_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "next", first_on_fail="next"),
        call_type="completion",
    )

    with pytest.raises(type(error)):
        await first.async_pre_call_deployment_hook(
            kwargs={**result, "guardrails": ["first"]}, call_type=CallTypes.completion
        )
    await second.async_pre_call_deployment_hook(
        kwargs={**result, "guardrails": ["second"]}, call_type=CallTypes.completion
    )

    assert (first.calls, second.calls) == (2, 1)


class _OpensLitellmMetadataGuardrail(_PipelineStepGuardrail):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        self.calls += 1
        data["litellm_metadata"] = {}
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return data


@pytest.mark.asyncio
async def test_pre_call_hook_names_a_step_that_ran_in_the_litellm_metadata_a_later_step_opened(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "pre_call")
    second: Final = _OpensLitellmMetadataGuardrail("second", "pre_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "next"),
        call_type="completion",
    )

    assert (first.calls, second.calls) == (1, 1)
    assert "applied_guardrails" not in result["metadata"]
    assert result["litellm_metadata"]["applied_guardrails"] == ["second", "first"]
    assert set(get_logging_caching_headers(result)["x-litellm-applied-guardrails"].split(",")) == {"first", "second"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("log_parked", "call_type", "bucket", "expected_after_response"),
    [
        pytest.param(True, "acompletion", "metadata", ["first"], id="success-log-waits-for-the-response-hooks"),
        pytest.param(True, "acompletion", "litellm_metadata", ["first"], id="success-log-waits-litellm-metadata"),
        pytest.param(False, "acompletion", "metadata", ["first", "second"], id="success-log-already-built"),
        pytest.param(
            True, "allm_passthrough_route", "metadata", ["first", "second"], id="pass-through-headers-already-out"
        ),
        pytest.param(
            True, "agenerate_content", "metadata", ["first", "second"], id="generate-content-adapter-logged-its-call"
        ),
    ],
)
async def test_post_call_pipeline_drops_the_steps_that_did_not_run_only_while_nothing_has_read_them(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    log_parked: bool,
    call_type: str,
    bucket: str,
    expected_after_response: list[str],
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    request: Final = _two_step_pipeline_data("post_call", "allow")

    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={
            "model": request["model"],
            "messages": request["messages"],
            bucket: request["metadata"],
            "litellm_logging_obj": _logging_obj(log_parked=log_parked, call_type=call_type),
        },
        call_type="completion",
    )
    assert data[bucket]["applied_guardrails"] == ["first", "second"]
    logged_metadata: Final = data[bucket].copy()

    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert (first.calls, second.calls) == (1, 0)
    assert data[bucket]["applied_guardrails"] == expected_after_response
    assert logged_metadata["applied_guardrails"] == expected_after_response


def _three_step_two_pipeline_data() -> dict[str, object]:
    runs_second: Final = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(guardrail="first", on_pass="next", on_fail="block"),
            PipelineStep(guardrail="second", on_pass="next", on_fail="block"),
        ],
    )
    stops_before_second: Final = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(guardrail="third", on_pass="allow", on_fail="block"),
            PipelineStep(guardrail="second", on_pass="next", on_fail="block"),
        ],
    )
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "guardrails": ["first", "second", "third"],
            "_guardrail_pipelines": [("runs-second", runs_second), ("stops-before-second", stops_before_second)],
            "_pipeline_managed_guardrails": {"first", "second", "third"},
        },
    }


@pytest.mark.asyncio
async def test_post_call_pipeline_keeps_a_step_an_earlier_pipeline_ran_that_a_later_one_never_reached(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrails: Final = [_PipelineStepGuardrail(name, "post_call") for name in ("first", "second", "third")]
    monkeypatch.setattr(litellm, "callbacks", guardrails)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={
            **_three_step_two_pipeline_data(),
            "litellm_logging_obj": _logging_obj(log_parked=True),
        },
        call_type="completion",
    )
    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert [guardrail.calls for guardrail in guardrails] == [1, 1, 1]
    assert data["metadata"]["applied_guardrails"] == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_held_stream_pipeline_keeps_a_step_an_earlier_pipeline_ran_that_a_later_one_never_reached(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrails: Final = [_PipelineStepGuardrail(name, "post_call") for name in ("first", "second", "third")]
    monkeypatch.setattr(litellm, "callbacks", guardrails)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    logging_obj: Final = _logging_obj(log_parked=False)

    async def stream_log(*args: object) -> None:
        return None

    logging_obj._on_deferred_stream_complete = stream_log
    auth: Final = make_user_api_key_auth(request_route="/v1/chat/completions")
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=auth,
        data={
            **_three_step_two_pipeline_data(),
            "stream": True,
            "litellm_logging_obj": logging_obj,
        },
        call_type="completion",
    )

    delivered: Final[list[object]] = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=auth, response=_async_chunk_iter(_stream_chunks()), request_data=data
        )
    ]

    assert len(delivered) == 2
    assert [guardrail.calls for guardrail in guardrails] == [1, 1, 1]
    assert data["metadata"]["applied_guardrails"] == ["first", "second", "third"]


def _ends_before_a_later_pipeline_data(ending: str) -> dict[str, object]:
    ends: Final = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="first", on_pass=ending)])
    never_reached: Final = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="second")])
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "guardrails": ["first", "second"],
            "_guardrail_pipelines": [("ends", ends), ("never-reached", never_reached)],
            "_pipeline_managed_guardrails": {"first", "second"},
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("ending", "raised"), [("block", HTTPException), ("modify_response", ModifyResponseException)])
async def test_post_call_pipeline_that_ends_the_request_drops_the_steps_of_a_later_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    raised: type[Exception],
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={**_ends_before_a_later_pipeline_data(ending), "litellm_logging_obj": _logging_obj(log_parked=True)},
        call_type="completion",
    )

    with pytest.raises(raised):
        await proxy_logging.post_call_success_hook(
            data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
        )

    assert (first.calls, second.calls) == (1, 0)
    assert data["metadata"]["applied_guardrails"] == ["first"]


def _blocks_before_a_later_request_pipeline_data() -> dict[str, object]:
    blocks: Final = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="first", on_pass="block")])
    request: Final = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="gate", on_pass="allow"), PipelineStep(guardrail="second", on_pass="next")],
    )
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "guardrails": ["first", "gate", "second"],
            "_guardrail_pipelines": [("blocks", blocks), ("request", request)],
            "_pipeline_managed_guardrails": {"first", "gate", "second"},
        },
    }


@pytest.mark.asyncio
async def test_post_call_pipeline_that_blocks_keeps_a_later_request_step_whose_guardrail_runs_outside_pipelines(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    gate: Final = _PipelineStepGuardrail("gate", "pre_call")
    second: Final = _PipelineStepGuardrail("second", ["pre_call", "post_call"])
    monkeypatch.setattr(litellm, "callbacks", [first, gate, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={**_blocks_before_a_later_request_pipeline_data(), "litellm_logging_obj": _logging_obj(log_parked=True)},
        call_type="completion",
    )

    with pytest.raises(HTTPException):
        await proxy_logging.post_call_success_hook(
            data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
        )

    assert sorted(data["metadata"]["applied_guardrails"]) == ["first", "gate", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "stream_end"), [("block", pytest.raises(HTTPException)), ("modify_response", nullcontext())]
)
async def test_held_stream_pipeline_that_ends_the_stream_drops_the_steps_of_a_later_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    stream_end: AbstractContextManager[object],
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    logging_obj: Final = _logging_obj(log_parked=False)

    async def stream_log(*args: object) -> None:
        return None

    logging_obj._on_deferred_stream_complete = stream_log
    auth: Final = make_user_api_key_auth(request_route="/v1/chat/completions")
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=auth,
        data={**_ends_before_a_later_pipeline_data(ending), "stream": True, "litellm_logging_obj": logging_obj},
        call_type="completion",
    )

    with stream_end:
        async for _item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=auth, response=_async_chunk_iter(_stream_chunks()), request_data=data
        ):
            pass

    assert (first.calls, second.calls) == (1, 0)
    assert data["metadata"]["applied_guardrails"] == ["first"]


@pytest.mark.asyncio
async def test_post_call_pipeline_keeps_a_step_that_never_ran_whose_guardrail_ran_outside_the_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", ["pre_call", "post_call"])
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={**_two_step_pipeline_data("post_call", "allow"), "litellm_logging_obj": _logging_obj(log_parked=True)},
        call_type="completion",
    )
    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert (first.calls, second.calls) == (1, 1)
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "expected"),
    [(("first", "second"), ["second"]), (("first",), None)],
    ids=["skipped-then-ran", "only-step-skipped"],
)
async def test_post_call_pipeline_drops_a_step_its_guardrail_skips_on_a_whole_response(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    steps: tuple[str, ...],
    expected: list[str] | None,
) -> None:
    guardrails: Final = [_PipelineStepGuardrail(name, "post_call") for name in steps]
    guardrails[0].apply_stream_scope("streaming")
    monkeypatch.setattr(litellm, "callbacks", guardrails)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    pipeline: Final = GuardrailPipeline(
        mode="post_call", steps=[PipelineStep(guardrail=name, on_pass="next", on_fail="block") for name in steps]
    )

    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {
                "guardrails": list(steps),
                "_guardrail_pipelines": [("governance", pipeline)],
                "_pipeline_managed_guardrails": set(steps),
            },
            "litellm_logging_obj": _logging_obj(log_parked=True),
        },
        call_type="completion",
    )
    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert [guardrail.calls for guardrail in guardrails] == [0, 1][: len(steps)]
    assert data["metadata"].get("applied_guardrails") == expected


class _OpensLitellmMetadataOnResponseGuardrail(_PipelineStepGuardrail):
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> None:
        self.calls += 1
        data["litellm_metadata"] = {"user_api_key_hash": "hashed"}


@pytest.mark.asyncio
async def test_post_call_pipeline_names_every_step_that_ran_in_metadata_after_a_step_opens_litellm_metadata(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _OpensLitellmMetadataOnResponseGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={**_two_step_pipeline_data("post_call", "next"), "litellm_logging_obj": _logging_obj(log_parked=True)},
        call_type="completion",
    )
    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert (first.calls, second.calls) == (1, 1)
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
async def test_post_call_pipeline_keeps_a_step_a_later_pipeline_runs_after_an_earlier_one_opens_litellm_metadata(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _OpensLitellmMetadataOnResponseGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    stops_before_second: Final = GuardrailPipeline(
        mode="post_call",
        steps=[PipelineStep(guardrail="first", on_pass="allow"), PipelineStep(guardrail="second", on_pass="next")],
    )
    stops_before_first: Final = GuardrailPipeline(
        mode="post_call",
        steps=[PipelineStep(guardrail="second", on_pass="allow"), PipelineStep(guardrail="first", on_pass="next")],
    )

    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {
                "guardrails": ["first", "second"],
                "_guardrail_pipelines": [
                    ("stops-before-second", stops_before_second),
                    ("stops-before-first", stops_before_first),
                ],
                "_pipeline_managed_guardrails": {"first", "second"},
            },
            "litellm_logging_obj": _logging_obj(log_parked=True),
        },
        call_type="completion",
    )
    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert (first.calls, second.calls) == (1, 1)
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
async def test_pre_call_hook_names_every_pipeline_step_when_the_pipelines_run_on_another_request(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "pre_call")
    second: Final = _PipelineStepGuardrail("second", "pre_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "allow"),
        call_type="completion",
        skip_guardrails=True,
    )

    assert (first.calls, second.calls) == (0, 0)
    assert result["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
async def test_deployment_hook_names_a_skipped_pre_call_step_it_ran(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "pre_call")
    second: Final = _PipelineStepGuardrail("second", "pre_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "allow"),
        call_type="completion",
    )

    await second.async_pre_call_deployment_hook(
        kwargs={**data, "guardrails": ["second"]}, call_type=CallTypes.completion
    )

    assert (first.calls, second.calls) == (1, 1)
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]
    assert second.deployment_hook_ran(data)
    assert not first.deployment_hook_ran(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", _PIPELINE_STEP_ERRORS)
async def test_deployment_hook_names_a_skipped_pre_call_step_that_raised(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "pre_call")
    second: Final = _RaisingPipelineStepGuardrail("second", error)
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_two_step_pipeline_data("pre_call", "allow"),
        call_type="completion",
    )

    with pytest.raises(type(error)):
        await second.async_pre_call_deployment_hook(
            kwargs={**data, "guardrails": ["second"]}, call_type=CallTypes.completion
        )

    assert (first.calls, second.calls) == (1, 1)
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
async def test_post_call_pipeline_keeps_a_skipped_step_a_deployment_hook_ran(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={**_two_step_pipeline_data("post_call", "allow"), "litellm_logging_obj": _logging_obj(log_parked=True)},
        call_type="completion",
    )

    await second.async_post_call_success_deployment_hook(
        request_data={**data, "guardrails": ["second"]},
        response=litellm.ModelResponse(),
        call_type=CallTypes.acompletion,
    )
    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert (first.calls, second.calls) == (1, 1)
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]


@pytest.mark.asyncio
async def test_deployment_hook_leaves_a_request_without_policy_pipelines_untouched() -> None:
    guardrail: Final = _PipelineStepGuardrail("second", "pre_call")
    kwargs: Final[dict[str, object]] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "guardrails": ["second"],
        "metadata": {"guardrails": ["second"]},
    }

    await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

    assert guardrail.calls == 1
    assert kwargs["metadata"] == {"guardrails": ["second"]}


@pytest.mark.asyncio
async def test_deployment_hook_names_a_pipeline_step_it_ran_before_any_guardrail_was_named() -> None:
    guardrail: Final = _PipelineStepGuardrail("second", "pre_call")
    metadata: Final[dict[str, object]] = {
        "guardrails": ["second"],
        "_pipeline_managed_guardrails": frozenset({"second"}),
    }
    kwargs: Final[dict[str, object]] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "guardrails": ["second"],
        "metadata": metadata,
    }

    await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

    assert guardrail.calls == 1
    assert metadata["applied_guardrails"] == ["second"]


@pytest.mark.asyncio
async def test_deployment_hook_names_a_pipeline_step_requested_only_in_the_other_metadata_bucket() -> None:
    guardrail: Final = _PipelineStepGuardrail("second", "pre_call")
    kwargs: Final[dict[str, object]] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "guardrails": ["second"],
        "metadata": {
            "guardrails": ["first"],
            "applied_guardrails": ["first"],
            "_pipeline_managed_guardrails": frozenset({"first", "second"}),
        },
        "litellm_metadata": {"guardrails": ["second"]},
    }

    await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

    assert guardrail.calls == 1
    assert sorted(get_logging_caching_headers(kwargs)["x-litellm-applied-guardrails"].split(",")) == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("named_bucket", ["metadata", "litellm_metadata"])
async def test_deployment_hook_names_a_pipeline_step_next_to_the_steps_already_named_when_both_buckets_exist(
    named_bucket: str,
) -> None:
    guardrail: Final = _PipelineStepGuardrail("second", "pre_call")
    metadata: Final[dict[str, object]] = {
        "guardrails": ["first", "second"],
        "_pipeline_managed_guardrails": frozenset({"first", "second"}),
    }
    litellm_metadata: Final[dict[str, object]] = {}
    {"metadata": metadata, "litellm_metadata": litellm_metadata}[named_bucket]["applied_guardrails"] = ["first"]
    kwargs: Final[dict[str, object]] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "guardrails": ["second"],
        "metadata": metadata,
        "litellm_metadata": litellm_metadata,
    }

    await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

    assert guardrail.calls == 1
    assert sorted(get_logging_caching_headers(kwargs)["x-litellm-applied-guardrails"].split(",")) == ["first", "second"]


@pytest.mark.asyncio
async def test_deployment_hook_records_a_pipeline_step_it_ran_without_naming_one_the_request_did_not_list() -> None:
    guardrail: Final = _PipelineStepGuardrail("second", "pre_call")
    kwargs: Final[dict[str, object]] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "guardrails": ["second"],
        "metadata": {"_pipeline_managed_guardrails": frozenset({"second"})},
    }

    await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

    assert guardrail.deployment_hook_ran(kwargs)
    assert not _PipelineStepGuardrail("first", "pre_call").deployment_hook_ran(kwargs)
    assert "applied_guardrails" not in kwargs["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("log_waits", "expected_after_stream"),
    [(True, ["first"]), (False, ["first", "second"])],
    ids=["stream-log-waits-for-the-pipeline", "stream-log-not-deferred"],
)
async def test_held_stream_pipeline_drops_the_steps_that_did_not_run_only_while_its_log_waits(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    log_waits: bool,
    expected_after_stream: list[str],
) -> None:
    first: Final = _PipelineStepGuardrail("first", "post_call")
    second: Final = _PipelineStepGuardrail("second", "post_call")
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    logging_obj: Final = _logging_obj(log_parked=False)

    async def stream_log(*args: object) -> None:
        return None

    logging_obj._on_deferred_stream_complete = stream_log if log_waits else None
    auth: Final = make_user_api_key_auth(request_route="/v1/chat/completions")
    data: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=auth,
        data={**_two_step_pipeline_data("post_call", "allow"), "stream": True, "litellm_logging_obj": logging_obj},
        call_type="completion",
    )
    assert data["metadata"]["applied_guardrails"] == ["first", "second"]
    logged_metadata: Final = data["metadata"].copy()

    delivered: Final[list[object]] = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=auth, response=_async_chunk_iter(_stream_chunks()), request_data=data
        )
    ]

    assert len(delivered) == 2
    assert (first.calls, second.calls) == (1, 0)
    assert data["metadata"]["applied_guardrails"] == expected_after_stream
    assert logged_metadata["applied_guardrails"] == expected_after_stream


@pytest.mark.asyncio
async def test_post_call_pipeline_replacement_response_reaches_caller(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    masked = litellm.ModelResponse()

    class MaskingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            return masked

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [MaskingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()

    out = await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert out is masked
    assert "response" not in data


@pytest.mark.asyncio
async def test_post_call_pipeline_replacement_chains_to_next_step_without_pass_data(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    masked = litellm.ModelResponse()
    seen: Dict[str, Any] = {}

    class MaskingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            return masked

    class RecordingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["response"] = response
            return None

    pipeline = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(guardrail="gr-mask", on_pass="next", on_fail="block"),
            PipelineStep(guardrail="gr-audit", on_pass="allow", on_fail="block"),
        ],
    )
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            MaskingGuardrail(guardrail_name="gr-mask", event_hook=GuardrailEventHooks.post_call, default_on=False),
            RecordingGuardrail(guardrail_name="gr-audit", event_hook=GuardrailEventHooks.post_call, default_on=False),
        ],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "_guardrail_pipelines": [("response-governance", pipeline)],
            "_pipeline_managed_guardrails": {"gr-mask", "gr-audit"},
        },
    }

    out = await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert out is masked
    assert seen["response"] is masked


def test_handle_pipeline_result_modify_response_carries_original_response():
    result = MagicMock()
    result.terminal_action = "modify_response"
    result.modify_response_message = "filtered"
    response = litellm.ModelResponse()

    with pytest.raises(ModifyResponseException) as info:
        ProxyLogging._handle_pipeline_result(
            result=result, data={"model": "m"}, policy_name="p", original_response=response
        )

    assert info.value.original_response is response


def test_handle_pipeline_result_allow_on_post_call_keeps_metadata_writes_only():
    data = {"a": 1, "metadata": {"guardrails": ["other"]}}
    result = MagicMock()
    result.terminal_action = "allow"
    result.modified_data = {
        "a": 2,
        "metadata": {"guardrails": ["other"], "applied_guardrails": ["gr-post"]},
        "response": object(),
    }

    out = ProxyLogging._handle_pipeline_result(
        result=result, data=data, policy_name="p", original_response=litellm.ModelResponse()
    )

    assert out is data
    assert data["a"] == 1
    assert "response" not in data
    assert data["metadata"] == {"guardrails": ["other"], "applied_guardrails": ["gr-post"]}


@pytest.mark.asyncio
async def test_post_call_pipeline_guardrail_metadata_writes_reach_request_data(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    class HeaderWritingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name="gr-post")
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response={"verdict": "pass"},
                request_data=data,
                guardrail_status="success",
            )
            return None

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [HeaderWritingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()

    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert data["metadata"]["applied_guardrails"] == ["gr-post"]
    slg_entries = data["metadata"]["standard_logging_guardrail_information"]
    assert len(slg_entries) == 1
    assert slg_entries[0]["guardrail_name"] == "gr-post"


@pytest.mark.asyncio
async def test_post_call_pipeline_block_keeps_guardrail_metadata_writes(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    class BlockingWriterGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name="gr-post")
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response={"verdict": "fail"},
                request_data=data,
                guardrail_status="guardrail_intervened",
            )
            raise HTTPException(status_code=400, detail={"error": "output blocked"})

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [BlockingWriterGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()

    with pytest.raises(HTTPException):
        await proxy_logging.post_call_success_hook(
            data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
        )

    assert data["metadata"]["applied_guardrails"] == ["gr-post"]
    slg_entries = data["metadata"]["standard_logging_guardrail_information"]
    assert len(slg_entries) == 1
    assert slg_entries[0]["guardrail_name"] == "gr-post"
    assert slg_entries[0]["guardrail_status"] == "guardrail_intervened"


@pytest.mark.asyncio
async def test_post_call_pipeline_managed_parallel_guardrail_runs_exactly_once(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {"count": 0}

    class CountingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["count"] += 1
            return None

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            CountingGuardrail(
                guardrail_name="gr-post",
                event_hook=GuardrailEventHooks.post_call,
                default_on=True,
                run_in_parallel=True,
            )
        ],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()

    await proxy_logging.post_call_success_hook(
        data=data, response=litellm.ModelResponse(), user_api_key_dict=make_user_api_key_auth()
    )

    assert seen["count"] == 1


@pytest.mark.asyncio
async def test_pre_call_pipeline_managed_parallel_guardrail_runs_exactly_once(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {"count": 0}

    class CountingGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen["count"] += 1
            return data

    pre_call_pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="gr-pre", on_pass="allow", on_fail="block")],
    )
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            CountingGuardrail(
                guardrail_name="gr-pre",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=True,
            )
        ],
    )
    data = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "_guardrail_pipelines": [("request-governance", pre_call_pipeline)],
            "_pipeline_managed_guardrails": {"gr-pre"},
        },
    }

    await proxy_logging.pre_call_hook(user_api_key_dict=make_user_api_key_auth(), data=data, call_type="completion")

    assert seen["count"] == 1


def _warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_streaming_request_whose_pipeline_guardrail_is_missing_streams_verbatim(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    monkeypatch.setattr(litellm, "callbacks", [])
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()
    delivered: List[Any] = []

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out = await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=data,
            call_type="completion",
            guardrails_only=True,
        )
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        ):
            delivered.append(item)

    assert out is not None
    assert out.get("stream") is True
    assert [item is chunk for item, chunk in zip(delivered, chunks)] == [True, True]
    assert len(delivered) == 2
    assert any("response-governance" in message and "gr-post" in message for message in _warnings(caplog))


def _background_response(status: str, text: str = "") -> ResponsesAPIResponse:
    output = (
        [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}] if text else []
    )
    return ResponsesAPIResponse(id="resp_bg", created_at=0, output=output, status=status)


def _output_blocking_callbacks(seen: dict[str, object]) -> list[CustomGuardrail]:
    class OutputBlockingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["response"] = response
            raise HTTPException(status_code=400, detail={"error": "output blocked"})

    return [
        OutputBlockingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("pending_status", ["queued", "in_progress"])
async def test_post_call_success_hook_waits_for_pending_background_response_before_running_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    pending_status: str,
) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks(seen))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(background=True)
    response = _background_response(pending_status)

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        out = await proxy_logging.post_call_success_hook(
            data=data, response=response, user_api_key_dict=make_user_api_key_auth()
        )

    assert out is response
    assert "response" not in seen
    assert not _warnings(caplog)
    assert any(
        "response-governance" in record.getMessage() and pending_status in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("final_status", ["completed", "incomplete"])
async def test_post_call_success_hook_runs_pipeline_on_retrieved_background_response(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    final_status: str,
) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks(seen))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data()
    response = _background_response(final_status, text="kumquat")

    with pytest.raises(HTTPException) as info:
        await proxy_logging.post_call_success_hook(
            data=data, response=response, user_api_key_dict=make_user_api_key_auth()
        )

    assert info.value.detail["error"] == "output blocked"
    assert seen["response"] is response


def _output_passing_callbacks() -> list[CustomGuardrail]:
    class OutputPassingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            return response

    return [
        OutputPassingGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)
    ]


def _claimed_post_call_pipeline_data(
    *policy_names: str, extra_guardrails: dict[str, list[str]] | None = None, policy_source: str | None = "model:m"
):
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    step = {"guardrail": "gr-post", "on_pass": "allow", "on_fail": "block"}
    get_policy_registry().load_policies(
        {
            policy_name: {
                "guardrails": {"add": ["gr-post", *(extra_guardrails or {}).get(policy_name, [])]},
                "pipeline": {"mode": "post_call", "steps": [step]},
            }
            for policy_name in policy_names
        }
    )
    pipeline = GuardrailPipeline(mode="post_call", steps=[PipelineStep(**step)])
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {
            "_guardrail_pipelines": [(policy_name, pipeline) for policy_name in policy_names],
            "_pipeline_managed_guardrails": {"gr-post"},
            "applied_policies": list(policy_names),
            "applied_guardrails": ["gr-post", *(g for gs in (extra_guardrails or {}).values() for g in gs)],
            "policy_sources": {policy_name: policy_source for policy_name in policy_names if policy_source is not None},
        },
    }


@pytest.fixture
def clear_policy_registry() -> Iterator[None]:
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    yield
    get_policy_registry().clear()


@pytest.mark.asyncio
async def test_pending_background_response_withdraws_the_deferred_policy_claims(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks({}))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _claimed_post_call_pipeline_data("response-governance")

    out = await proxy_logging.post_call_success_hook(
        data=data, response=_background_response("queued"), user_api_key_dict=make_user_api_key_auth()
    )

    assert out.status == "queued"
    assert "applied_policies" not in data["metadata"]
    assert "policy_sources" not in data["metadata"]
    assert "applied_guardrails" not in data["metadata"]


@pytest.mark.asyncio
async def test_pending_background_response_warns_when_the_deferred_policy_was_matched_through_a_tag(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks({}))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _claimed_post_call_pipeline_data("response-governance", policy_source="tag:governed+model:m")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out = await proxy_logging.post_call_success_hook(
            data=data, response=_background_response("queued"), user_api_key_dict=make_user_api_key_auth()
        )

    assert out.status == "queued"
    assert "policy_sources" not in data["metadata"]
    assert [message for message in _warnings(caplog) if "through a request tag" in message] == [
        "Policy engine: background response resp_bg matched post_call policies through a request tag at submit; "
        "retrieval re-matches only the key, team, and model scopes, so a tag carried in the request body "
        "does not govern the completed response: response-governance"
    ]


@pytest.mark.asyncio
async def test_pending_background_response_warns_when_the_deferred_policy_came_from_the_request_body(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks({}))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _claimed_post_call_pipeline_data("body-governance", policy_source=None)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out = await proxy_logging.post_call_success_hook(
            data=data, response=_background_response("queued"), user_api_key_dict=make_user_api_key_auth()
        )

    assert out.status == "queued"
    assert "policy_sources" not in data["metadata"]
    assert _warnings(caplog) == [
        "Policy engine: background response resp_bg matched post_call policies through the request body's policies "
        "list at submit; retrieval carries no request body, so those policies do not govern the completed "
        "response: body-governance"
    ]


@pytest.mark.asyncio
async def test_pending_background_response_matched_through_its_model_does_not_warn(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks({}))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_logging.post_call_success_hook(
            data=_claimed_post_call_pipeline_data("response-governance"),
            response=_background_response("queued"),
            user_api_key_dict=make_user_api_key_auth(),
        )

    assert _warnings(caplog) == []


@pytest.mark.asyncio
async def test_pending_background_response_keeps_the_claim_of_a_policy_that_runs_outside_its_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", _output_blocking_callbacks({}))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _claimed_post_call_pipeline_data(
        "input-and-output-governance",
        "response-governance",
        extra_guardrails={"input-and-output-governance": ["gr-pre"]},
    )

    await proxy_logging.post_call_success_hook(
        data=data, response=_background_response("in_progress"), user_api_key_dict=make_user_api_key_auth()
    )

    assert data["metadata"]["applied_policies"] == ["input-and-output-governance"]
    assert data["metadata"]["applied_guardrails"] == ["gr-pre"]
    assert data["metadata"]["policy_sources"] == {"input-and-output-governance": "model:m"}


@pytest.mark.asyncio
async def test_pending_background_response_keeps_the_claim_of_a_default_on_guardrail_that_ran_pre_call(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
) -> None:
    class DualStageGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            return response

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [DualStageGuardrail(guardrail_name="gr-post", event_hook=["pre_call", "post_call"], default_on=True)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _claimed_post_call_pipeline_data("response-governance")

    await proxy_logging.post_call_success_hook(
        data=data, response=_background_response("queued"), user_api_key_dict=make_user_api_key_auth()
    )

    assert "applied_policies" not in data["metadata"]
    assert data["metadata"]["applied_guardrails"] == ["gr-post"]


@pytest.mark.asyncio
async def test_retrieved_background_response_keeps_the_policy_claim_once_its_pipeline_ran(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    clear_policy_registry: None,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", _output_passing_callbacks())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _claimed_post_call_pipeline_data("response-governance")

    await proxy_logging.post_call_success_hook(
        data=data, response=_background_response("completed", text="fine"), user_api_key_dict=make_user_api_key_auth()
    )

    assert data["metadata"]["applied_policies"] == ["response-governance"]
    assert data["metadata"]["policy_sources"] == {"response-governance": "model:m"}
    assert data["metadata"]["applied_guardrails"] == ["gr-post"]


@pytest.mark.asyncio
async def test_pre_call_hook_stays_quiet_on_background_request_with_post_call_pipeline(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    data = _post_call_pipeline_data(background=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out = await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=data,
            call_type="aresponses",
            guardrails_only=True,
        )

    assert out is not None
    assert out.get("background") is True
    assert not _warnings(caplog)


# ---------------------------------------------------------------------------
# post_call pipelines on streaming responses
# ---------------------------------------------------------------------------


def _unified_stream_guardrail(seen: Dict[str, Any], block: bool = False) -> CustomGuardrail:
    class UnifiedStreamGuardrail(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            seen["count"] = seen.get("count", 0) + 1
            seen["input_type"] = input_type
            if block:
                raise HTTPException(status_code=400, detail={"error": "output blocked"})
            return inputs

    return UnifiedStreamGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)


def _stream_chunks() -> List[Any]:
    return [
        litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]),
        litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]),
    ]


async def _async_chunk_iter(chunks: List[Any]):
    for chunk in chunks:
        yield chunk


def _legacy_hook_stream_guardrail(
    seen: Dict[str, Any],
    rewrite: Callable[[Any], Any] | None = None,
    raises: Exception | None = None,
    native_lifecycle: bool = False,
) -> CustomGuardrail:
    class LegacyHookGuardrail(CustomGuardrail):
        use_native_lifecycle_hooks = native_lifecycle

        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["count"] = seen.get("count", 0) + 1
            seen["data"] = data
            seen["user_api_key_dict"] = user_api_key_dict
            seen["response"] = deepcopy(response)
            if raises is not None:
                raise raises
            return None if rewrite is None else rewrite(response)

    if native_lifecycle:

        class NativeLifecycleGuardrail(LegacyHookGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise AssertionError("a guardrail that keeps its native hooks never runs apply_guardrail")

        return NativeLifecycleGuardrail(
            guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False
        )
    return LegacyHookGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False)


def _iterator_hook_only_guardrail(name: str, seen: Dict[str, Any]) -> CustomGuardrail:
    class IteratorHookGuardrail(CustomGuardrail):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            seen["count"] = seen.get("count", 0) + 1
            async for item in response:
                item.choices[0].delta.content = f"[governed] {item.choices[0].delta.content}"
                yield item

    return IteratorHookGuardrail(guardrail_name=name, event_hook=GuardrailEventHooks.post_call, default_on=True)


def _iterator_and_legacy_hook_guardrail(name: str, seen: Dict[str, Any]) -> CustomGuardrail:
    class IteratorAndLegacyHookGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            seen["success_hook_calls"] = seen.get("success_hook_calls", 0) + 1
            return None

        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            seen["iterator_hook_calls"] = seen.get("iterator_hook_calls", 0) + 1
            async for item in response:
                item.choices[0].delta.content = f"[governed] {item.choices[0].delta.content}"
                yield item

    return IteratorAndLegacyHookGuardrail(
        guardrail_name=name, event_hook=GuardrailEventHooks.post_call, default_on=True
    )


def _rewritten_model_response(response: Any) -> litellm.ModelResponse:
    payload = response.model_dump()
    payload["choices"][0]["message"]["content"] = "[REWRITTEN] " + payload["choices"][0]["message"]["content"]
    return litellm.ModelResponse(**payload)


def _two_choice_stream_chunks() -> List[Any]:
    return [
        litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]),
        litellm.ModelResponseStream(choices=[{"index": 1, "delta": {"content": "bonjour "}, "finish_reason": None}]),
        litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]),
        litellm.ModelResponseStream(choices=[{"index": 1, "delta": {"content": "monde"}, "finish_reason": "stop"}]),
    ]


def _rewritten_every_choice(response: Any) -> litellm.ModelResponse:
    payload = response.model_dump()
    for choice in payload["choices"]:
        choice["message"]["content"] = "[REWRITTEN] " + choice["message"]["content"]
    return litellm.ModelResponse(**payload)


def test_streamable_post_call_pipelines_keeps_hook_guardrails_and_drops_iterator_only(
    make_user_api_key_auth, monkeypatch, caplog
):
    supported = _unified_stream_guardrail({})
    legacy = _legacy_hook_stream_guardrail({})
    legacy.guardrail_name = "gr-legacy"
    iterator_only = _iterator_hook_only_guardrail("gr-iterator", {})
    monkeypatch.setattr(litellm, "callbacks", [supported, legacy, iterator_only])
    governed = GuardrailPipeline(
        mode="post_call",
        steps=[PipelineStep(guardrail="gr-post", on_fail="next"), PipelineStep(guardrail="gr-legacy", on_fail="block")],
    )
    ungoverned = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(guardrail="gr-post", on_fail="next"),
            PipelineStep(guardrail="gr-iterator", on_fail="block"),
        ],
    )
    pre_call = GuardrailPipeline(mode="pre_call", steps=[PipelineStep(guardrail="gr-iterator", on_fail="block")])
    data = {
        "metadata": {"_guardrail_pipelines": [("governed", governed), ("ungoverned", ungoverned), ("req", pre_call)]}
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        streamable = _streamable_post_call_pipelines(data, make_user_api_key_auth(request_route="/v1/chat/completions"))

    assert streamable == (("governed", governed),)
    assert any("'ungoverned'" in message and "gr-iterator" in message for message in _warnings(caplog))
    assert not any("'governed'" in message or "gr-legacy" in message for message in _warnings(caplog))


@pytest.mark.parametrize(
    "request_route",
    ["/v1beta/models/gemini-2.5-flash:streamGenerateContent", "/a2a/agent"],
)
def test_streamable_post_call_pipelines_keeps_legacy_hooks_off_routes_that_assemble_no_response(
    make_user_api_key_auth, monkeypatch, caplog, request_route
):
    monkeypatch.setattr(litellm, "callbacks", [_legacy_hook_stream_guardrail({})])
    legacy = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="gr-post", on_fail="block")])
    data = {"metadata": {"_guardrail_pipelines": [("legacy-governance", legacy)]}}
    auth = make_user_api_key_auth(request_route=request_route)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        streamable = _streamable_post_call_pipelines(data, auth)

    assert streamable == ()
    assert stream_gated_guardrail_names(data, auth) == frozenset()
    assert any("'legacy-governance'" in message and "gr-post" in message for message in _warnings(caplog))


def test_streamable_post_call_pipelines_keeps_guardrails_with_their_own_iterator_hook_on_their_own_path(
    make_user_api_key_auth, monkeypatch, caplog
):
    monkeypatch.setattr(litellm, "callbacks", [_iterator_and_legacy_hook_guardrail("gr-post", {})])
    both_hooks = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="gr-post", on_fail="block")])
    data = {"metadata": {"_guardrail_pipelines": [("both-hooks", both_hooks)]}}
    auth = make_user_api_key_auth(request_route="/v1/chat/completions")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        streamable = _streamable_post_call_pipelines(data, auth)

    assert streamable == ()
    assert stream_gated_guardrail_names(data, auth) == frozenset()
    assert any("'both-hooks'" in message and "gr-post" in message for message in _warnings(caplog))


def test_streamable_post_call_pipelines_is_empty_on_route_without_translation(
    make_user_api_key_auth, monkeypatch, caplog
):
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail({})])
    governed = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="gr-post", on_fail="block")])
    data = {"metadata": {"_guardrail_pipelines": [("governed", governed)]}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        streamable = _streamable_post_call_pipelines(data, make_user_api_key_auth(request_route="/custom/stream"))

    assert streamable == ()
    assert any("/custom/stream" in message and "governed" in message for message in _warnings(caplog))


def test_streamable_post_call_pipelines_is_empty_without_post_call_pipelines(make_user_api_key_auth, caplog):
    pre_call = GuardrailPipeline(mode="pre_call", steps=[PipelineStep(guardrail="g", on_fail="block")])
    auth = make_user_api_key_auth(request_route="/custom/stream")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        assert _streamable_post_call_pipelines({"metadata": {"_guardrail_pipelines": [("p", pre_call)]}}, auth) == ()
        assert _streamable_post_call_pipelines({"stream": True}, auth) == ()

    assert _warnings(caplog) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("request_route", [None, "/v1/chat/completions"])
async def test_pre_call_hook_allows_streaming_when_pipeline_guardrail_supports_unified(
    proxy_logging, make_user_api_key_auth, monkeypatch, request_route
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen)])
    data = _post_call_pipeline_data(stream=True)

    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(request_route=request_route),
        data=data,
        call_type="completion",
        guardrails_only=True,
    )

    assert out is not None
    assert out.get("stream") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("native_lifecycle", [False, True])
async def test_streaming_iterator_hook_runs_legacy_hook_and_delivers_its_rewrite(
    proxy_logging, make_user_api_key_auth, monkeypatch, native_lifecycle, caplog
):
    seen: Dict[str, Any] = {}
    guardrail = _legacy_hook_stream_guardrail(
        seen, rewrite=_rewritten_model_response, native_lifecycle=native_lifecycle
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()
    auth = make_user_api_key_auth(request_route="/v1/chat/completions")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out = await proxy_logging.pre_call_hook(
            user_api_key_dict=auth, data=data, call_type="completion", guardrails_only=True
        )
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=auth, response=_async_chunk_iter(chunks), request_data=data
            )
        ]

    assert out is not None and out.get("stream") is True
    assert seen["count"] == 1
    assert isinstance(seen["response"], litellm.ModelResponse)
    assert seen["response"].choices[0].message.content == "hello world"
    assert seen["data"]["messages"] == data["messages"]
    assert seen["user_api_key_dict"] is auth
    assert [id(item) for item in delivered] == [id(chunk) for chunk in chunks]
    assert delivered[0].choices[0].delta.content == "[REWRITTEN] hello world"
    assert delivered[1].choices[0].delta.content in (None, "")
    assert delivered[1].choices[0].finish_reason == "stop"
    assert data["metadata"]["applied_guardrails"] == ["gr-post"]
    assert _warnings(caplog) == []


@pytest.mark.asyncio
async def test_streaming_iterator_hook_delivers_legacy_hook_rewrite_on_every_choice(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    seen: Dict[str, Any] = {}
    guardrail = _legacy_hook_stream_guardrail(seen, rewrite=_rewritten_every_choice)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _two_choice_stream_chunks()
    auth = make_user_api_key_auth(request_route="/v1/chat/completions")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=auth, data=data, call_type="completion", guardrails_only=True
        )
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=auth, response=_async_chunk_iter(chunks), request_data=data
            )
        ]

    assert [choice.message.content for choice in seen["response"].choices] == ["hello world", "bonjour monde"]
    assert [id(item) for item in delivered] == [id(chunk) for chunk in chunks]
    assert [(item.choices[0].index, item.choices[0].delta.content) for item in delivered] == [
        (0, "[REWRITTEN] hello world"),
        (1, "[REWRITTEN] bonjour monde"),
        (0, ""),
        (1, ""),
    ]
    assert [item.choices[0].finish_reason for item in delivered] == [None, None, "stop", "stop"]
    assert _warnings(caplog) == []


def _text_completion_chunk(text: str, finish_reason: str | None = None) -> TextCompletionResponse:
    return TextCompletionResponse(
        id="cmpl-1", model="m", choices=[TextChoices(index=0, text=text, finish_reason=finish_reason)]
    )


def _rewritten_text_completion(response: Any) -> TextCompletionResponse:
    return TextCompletionResponse(
        id=response.id,
        model=response.model,
        choices=[TextChoices(index=0, text="[REWRITTEN] " + response.choices[0].text, finish_reason="stop")],
    )


@pytest.mark.asyncio
async def test_streaming_iterator_hook_delivers_legacy_hook_rewrite_on_a_text_completion_stream(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_legacy_hook_stream_guardrail(seen, rewrite=_rewritten_text_completion)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = {**_post_call_pipeline_data(stream=True), "prompt": "hi"}
    chunks = [_text_completion_chunk("hello "), _text_completion_chunk("world"), _text_completion_chunk("", "stop")]
    auth = make_user_api_key_auth(request_route="/v1/completions")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=auth, data=data, call_type="text_completion", guardrails_only=True
        )
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=auth, response=_async_chunk_iter(chunks), request_data=data
            )
        ]

    assert isinstance(seen["response"], TextCompletionResponse)
    assert seen["response"].choices[0].text == "hello world"
    assert [(item.choices[0].text, item.choices[0].finish_reason) for item in delivered] == [
        ("[REWRITTEN] hello world", None),
        ("", None),
        ("", "stop"),
    ]
    assert data["metadata"]["applied_guardrails"] == ["gr-post"]
    assert _warnings(caplog) == []


class _FlatBlockGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        if any("kumquat" in text for text in inputs.get("texts") or []):
            raise HTTPException(status_code=400, detail="flat guardrail blocked kumquat")
        return inputs


@pytest.mark.asyncio
async def test_streaming_iterator_hook_delivers_a_flat_guardrail_block_on_a_text_completion_stream_under_a_pipeline(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Final[Dict[str, Any]] = {}
    flat: Final = _FlatBlockGuardrail(
        guardrail_name="flat-block", event_hook=GuardrailEventHooks.post_call, default_on=True
    )
    monkeypatch.setattr(litellm, "callbacks", [flat, _live_scan_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data: Final = {**_post_call_pipeline_data(stream=True), "prompt": "hi"}
    chunks: Final = [
        _text_completion_chunk("A kum"),
        _text_completion_chunk("quat tart"),
        _text_completion_chunk("", "stop"),
    ]
    auth: Final = make_user_api_key_auth(request_route="/v1/completions")

    await proxy_logging.pre_call_hook(
        user_api_key_dict=auth, data=data, call_type="text_completion", guardrails_only=True
    )
    delivered: Final = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=auth, response=_async_chunk_iter(chunks), request_data=data
        )
    ]

    assert seen["texts"] == ["A kumquat tart"]
    assert isinstance(delivered[-1], bytes)
    assert json.loads(delivered[-1].decode().removeprefix("data: "))["error"]["message"] == (
        "flat guardrail blocked kumquat"
    )


@pytest.mark.asyncio
async def test_streaming_iterator_hook_live_pipeline_scans_what_a_disconnected_text_completion_client_received(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Final[Dict[str, Any]] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data: Final = {**_post_call_pipeline_data(step=_DETECT_ONLY_STEP, stream=True), "prompt": "hi"}
    chunks: Final = [
        _text_completion_chunk("hello "),
        _text_completion_chunk("world"),
        _text_completion_chunk("", "stop"),
    ]
    auth: Final = make_user_api_key_auth(request_route="/v1/completions")

    await proxy_logging.pre_call_hook(
        user_api_key_dict=auth, data=data, call_type="text_completion", guardrails_only=True
    )
    stream: Final = proxy_logging.async_post_call_streaming_iterator_hook(
        user_api_key_dict=auth, response=_async_chunk_iter(chunks), request_data=data
    )
    first: Final = await stream.__anext__()
    await stream.aclose()

    assert first.choices[0].text == "hello "
    assert seen["texts"] == ["hello "]
    assert _post_call_statuses(data) == ["success"]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_releases_stream_untouched_when_legacy_hook_returns_none(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_legacy_hook_stream_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    assert seen["count"] == 1
    assert [id(item) for item in delivered] == [id(chunk) for chunk in chunks]
    assert [item.choices[0].delta.content for item in delivered] == ["hello ", "world"]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_ends_stream_with_legacy_hook_exception(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}
    blocked = HTTPException(status_code=400, detail={"error": "output blocked"})
    monkeypatch.setattr(litellm, "callbacks", [_legacy_hook_stream_guardrail(seen, raises=blocked)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    delivered: List[Any] = []

    async def _drain() -> None:
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(_stream_chunks()),
            request_data=data,
        ):
            delivered.append(item)

    with pytest.raises(HTTPException) as info:
        await _drain()

    assert seen["count"] == 1
    assert delivered == []
    assert info.value is blocked


@pytest.mark.asyncio
async def test_streaming_iterator_hook_delivers_legacy_hook_rewrite_on_anthropic_sse(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}

    def rewrite(response: Any) -> Dict[str, Any]:
        return {**response, "content": [{"type": "text", "text": "[REWRITTEN] " + response["content"][0]["text"]}]}

    monkeypatch.setattr(litellm, "callbacks", [_legacy_hook_stream_guardrail(seen, rewrite=rewrite)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
            response=_async_chunk_iter(_anthropic_sse_chunks()),
            request_data=data,
        )
    ]

    assert seen["count"] == 1
    assert seen["response"]["content"][0]["text"] == "hello world"
    assert seen["response"]["role"] == "assistant"
    raw = b"".join(delivered).decode()
    assert "[REWRITTEN] hello world" in raw
    assert raw.count("event: content_block_delta") == 1
    for expected_event in (
        "message_start",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ):
        assert f"event: {expected_event}" in raw


@pytest.mark.asyncio
async def test_streaming_iterator_hook_runs_iterator_hook_guardrail_whose_pipeline_cannot_stream(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_iterator_hook_only_guardrail("gr-post", seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
                response=_async_chunk_iter(_stream_chunks()),
                request_data=data,
            )
        ]

    assert seen["count"] == 1
    assert [item.choices[0].delta.content for item in delivered] == ["[governed] hello ", "[governed] world"]
    assert any("'response-governance'" in message and "gr-post" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_streaming_iterator_hook_runs_the_iterator_hook_of_a_guardrail_that_also_has_a_post_call_hook(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_iterator_and_legacy_hook_guardrail("gr-post", seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
                response=_async_chunk_iter(_stream_chunks()),
                request_data=data,
            )
        ]

    assert seen == {"iterator_hook_calls": 1}
    assert [item.choices[0].delta.content for item in delivered] == ["[governed] hello ", "[governed] world"]
    assert any("'response-governance'" in message and "gr-post" in message for message in _warnings(caplog))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rewrite_attribute, value",
    [
        ("mask_response_content", True),
        ("streaming_transform_mode", "incremental_diff"),
        ("guardrail_config", {"streaming_transform_mode": "incremental_diff"}),
    ],
)
async def test_pre_call_hook_allows_streaming_when_pipeline_guardrail_rewrites_streamed_content(
    proxy_logging, make_user_api_key_auth, monkeypatch, rewrite_attribute, value
):
    seen: Dict[str, Any] = {}
    guardrail = _unified_stream_guardrail(seen)
    setattr(guardrail, rewrite_attribute, value)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    data = _post_call_pipeline_data(stream=True)

    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
        data=data,
        call_type="completion",
        guardrails_only=True,
    )

    assert out is not None
    assert out.get("stream") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [ContentFilterAction.MASK, ContentFilterAction.BLOCK])
async def test_pre_call_hook_allows_streaming_when_content_filter_step_masks_or_blocks(
    proxy_logging, make_user_api_key_auth, monkeypatch, action
):
    guardrail = ContentFilterGuardrail(
        guardrail_name="gr-post",
        event_hook=GuardrailEventHooks.post_call,
        blocked_words=[BlockedWord(keyword="persimmon", action=action)],
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    data = _post_call_pipeline_data(stream=True)
    user_api_key_dict = make_user_api_key_auth(request_route="/v1/chat/completions")

    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=user_api_key_dict, data=data, call_type="completion", guardrails_only=True
    )

    assert out is not None and out.get("stream") is True


@pytest.mark.asyncio
async def test_pre_call_hook_allows_streaming_when_content_filter_category_masks(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    guardrail = ContentFilterGuardrail(
        guardrail_name="gr-post",
        event_hook=GuardrailEventHooks.post_call,
        categories=[{"category": "bias_gender", "enabled": True, "action": "MASK"}],
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    data = _post_call_pipeline_data(stream=True)
    user_api_key_dict = make_user_api_key_auth(request_route="/v1/chat/completions")

    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=user_api_key_dict, data=data, call_type="completion", guardrails_only=True
    )

    assert out is not None and out.get("stream") is True


@pytest.mark.asyncio
async def test_streaming_iterator_hook_releases_stream_when_route_has_no_guardrail_translation(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen)])
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()
    delivered: List[Any] = []

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out = await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/custom/stream"),
            data=data,
            call_type="completion",
            guardrails_only=True,
        )
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/custom/stream"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        ):
            delivered.append(item)

    assert out is not None
    assert [item is chunk for item, chunk in zip(delivered, chunks)] == [True, True]
    assert len(delivered) == 2
    assert seen.get("count") is None
    assert any("/custom/stream" in message and "response-governance" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_allow_releases_buffered_chunks(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    assert [id(item) for item in delivered] == [id(chunk) for chunk in chunks]
    assert seen["count"] == 1
    assert seen["input_type"] == "response"


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_block_withholds_all_chunks(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen, block=True)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    delivered: List[Any] = []

    async def _drain() -> None:
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(_stream_chunks()),
            request_data=data,
        ):
            delivered.append(item)

    with pytest.raises(HTTPException) as info:
        await _drain()

    assert delivered == []
    assert info.value.status_code == 400
    assert "output blocked" in str(info.value.detail)


def _rewriting_stream_guardrail(transform: Callable[[Dict[str, Any]], Dict[str, Any]]) -> CustomGuardrail:
    class RewritingStreamGuardrail(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            return {**inputs, **transform(inputs)}

    return RewritingStreamGuardrail(
        guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=False
    )


def _tool_call_stream_chunks() -> List[Any]:
    tool_call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"ssn": "123"}'},
    }
    return [
        litellm.ModelResponseStream(
            choices=[{"index": 0, "delta": {"tool_calls": [tool_call]}, "finish_reason": None}]
        ),
        litellm.ModelResponseStream(choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]),
    ]


def _echoed_tool_call_dicts(arguments: str) -> List[Dict[str, Any]]:
    return [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("on_fail, on_error", [("block", None), ("next", "next")])
async def test_streaming_iterator_hook_pipeline_delivers_runtime_tool_call_rewrite(
    proxy_logging, make_user_api_key_auth, monkeypatch, on_fail, on_error, caplog
):
    transform = lambda inputs: {"tool_calls": _echoed_tool_call_dicts('{"ssn": "[MASKED]"}')}  # noqa: E731
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(transform)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    step = PipelineStep(guardrail="gr-post", on_pass="allow", on_fail=on_fail, on_error=on_error)
    data = _post_call_pipeline_data(step=step, stream=True)
    delivered: List[Any] = []

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(_tool_call_stream_chunks()),
            request_data=data,
        ):
            delivered.append(item)

    assert len(delivered) == 2
    delivered_tool_call = delivered[0].choices[0].delta.tool_calls[0]
    assert delivered_tool_call.function.arguments == '{"ssn": "[MASKED]"}'
    assert delivered_tool_call.function.name == "lookup"
    assert delivered_tool_call.id == "call_1"
    assert delivered[1].choices[0].finish_reason == "tool_calls"
    assert not any("discarded" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_delivers_runtime_text_rewrite(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    transform = lambda inputs: {"texts": ["hello [MASKED]"]}  # noqa: E731
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(transform)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    assert [id(item) for item in delivered] == [id(chunk) for chunk in chunks]
    assert delivered[0].choices[0].delta.content == "hello [MASKED]"
    assert delivered[1].choices[0].delta.content in (None, "")
    assert delivered[1].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_chains_text_rewrites_across_steps(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    second_step_saw: Dict[str, Any] = {}

    class FirstMask(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            return {**inputs, "texts": [text.replace("world", "[MASKED]") for text in inputs["texts"]]}

    class SecondMask(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            second_step_saw["texts"] = list(inputs["texts"])
            return {**inputs, "texts": [text.replace("hello", "[GREETING]") for text in inputs["texts"]]}

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            FirstMask(guardrail_name="gr-first", event_hook=GuardrailEventHooks.post_call, default_on=False),
            SecondMask(guardrail_name="gr-second", event_hook=GuardrailEventHooks.post_call, default_on=False),
        ],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    pipeline = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(guardrail="gr-first", on_pass="next", on_fail="block"),
            PipelineStep(guardrail="gr-second", on_pass="allow", on_fail="block"),
        ],
    )
    data = _post_call_pipeline_data(stream=True)
    data["metadata"]["_guardrail_pipelines"] = [("response-governance", pipeline)]
    chunks = _stream_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    assert second_step_saw["texts"] == ["hello [MASKED]"]
    assert delivered[0].choices[0].delta.content == "[GREETING] [MASKED]"
    assert delivered[1].choices[0].delta.content in (None, "")
    assert delivered[1].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_chunks, transform",
    [
        (_stream_chunks, lambda inputs: {"texts": tuple(inputs["texts"])}),
        (_tool_call_stream_chunks, lambda inputs: {"tool_calls": _echoed_tool_call_dicts('{"ssn": "123"}')}),
    ],
    ids=["texts_as_tuple", "tool_calls_as_dicts"],
)
async def test_streaming_iterator_hook_pipeline_releases_stream_echoed_in_another_shape(
    proxy_logging, make_user_api_key_auth, monkeypatch, make_chunks, transform
):
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(transform)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = make_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    assert [id(item) for item in delivered] == [id(chunk) for chunk in chunks]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_skips_pipeline_and_warns_without_request_route(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _stream_chunks()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(),
                response=_async_chunk_iter(chunks),
                request_data=data,
            )
        ]

    assert [item is chunk for item, chunk in zip(delivered, chunks)] == [True, True]
    assert len(delivered) == 2
    assert seen.get("count") is None
    assert any("response-governance" in message and "route None" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_per_chunk_streaming_hook_runs_pipeline_managed_guardrail_without_request_route(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}

    class UnifiedRecordingGuardrail(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict, response):
            seen[self.guardrail_name] = seen.get(self.guardrail_name, 0) + 1
            return None

        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            return inputs

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            UnifiedRecordingGuardrail(
                guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=True
            )
        ],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    result = await proxy_logging.async_post_call_streaming_hook(
        data=data,
        response=_stream_chunks()[0],
        user_api_key_dict=make_user_api_key_auth(),
    )

    assert result is not None
    assert seen["gr-post"] == 1


def _anthropic_sse_chunks() -> List[bytes]:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "m",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello world"}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in events]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_modify_response_emits_translated_block(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen, block=True)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    pipeline = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(
                guardrail="gr-post",
                on_pass="allow",
                on_fail="modify_response",
                modify_response_message="content policy block",
            )
        ],
    )
    data = _post_call_pipeline_data(stream=True)
    data["metadata"]["_guardrail_pipelines"] = [("response-governance", pipeline)]
    chunks = _anthropic_sse_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    raw = b"".join(delivered).decode()
    assert seen["count"] == 1
    assert "content policy block" in raw
    assert "hello world" not in raw
    assert not any(item is chunk for item in delivered for chunk in chunks)


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_modify_response_replaces_a_text_completion_stream(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Final[Dict[str, Any]] = {}
    monkeypatch.setattr(litellm, "callbacks", [_unified_stream_guardrail(seen, block=True)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    pipeline: Final = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(
                guardrail="gr-post",
                on_pass="allow",
                on_fail="modify_response",
                modify_response_message="content policy block",
            )
        ],
    )
    data: Final = {**_post_call_pipeline_data(stream=True), "prompt": "hi"}
    data["metadata"]["_guardrail_pipelines"] = [("response-governance", pipeline)]
    chunks: Final = [
        _text_completion_chunk("hello "),
        _text_completion_chunk("world"),
        _text_completion_chunk("", "stop"),
    ]
    auth: Final = make_user_api_key_auth(request_route="/v1/completions")

    await proxy_logging.pre_call_hook(
        user_api_key_dict=auth, data=data, call_type="text_completion", guardrails_only=True
    )
    delivered: Final = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=auth, response=_async_chunk_iter(chunks), request_data=data
        )
    ]

    frames: Final = [json.loads(item.decode().removeprefix("data: ")) for item in delivered]
    assert seen["count"] == 1
    assert [(frame["choices"][0]["text"], frame["choices"][0].get("finish_reason")) for frame in frames] == [
        ("content policy block", None),
        ("", "content_filter"),
    ]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_delivers_text_rewrite_on_anthropic_sse(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    transform = lambda inputs: {"texts": ["hello [MASKED]"]}  # noqa: E731
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(transform)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _anthropic_sse_chunks()

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
            response=_async_chunk_iter(chunks),
            request_data=data,
        )
    ]

    raw = b"".join(delivered).decode()
    assert "hello [MASKED]" in raw
    assert "hello world" not in raw
    assert raw.count("event: content_block_delta") == 1
    for expected_event in (
        "message_start",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ):
        assert f"event: {expected_event}" in raw


@pytest.mark.asyncio
async def test_pipeline_executor_discards_text_rewrite_when_translation_lacks_write_back(monkeypatch, caplog):
    from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
    from litellm.proxy.policy_engine.pipeline_executor import PipelineExecutor

    class NoWriteBackTranslation(BaseTranslation):
        async def process_input_messages(self, data, guardrail_to_apply, litellm_logging_obj):
            return data

        async def process_output_response(self, response, guardrail_to_apply, litellm_logging_obj, **kwargs):
            return response

        async def process_output_streaming_response(
            self,
            responses_so_far,
            guardrail_to_apply,
            litellm_logging_obj,
            user_api_key_dict=None,
            request_data=None,
            stream_transform_sink=None,
            deliver_ended_stream_rewrites=False,
        ):
            assert deliver_ended_stream_rewrites is False
            await guardrail_to_apply.apply_guardrail(
                inputs={"texts": ["hello world"]},
                request_data=request_data or {},
                input_type="response",
            )
            return responses_so_far

    transform = lambda inputs: {"texts": ["hello [MASKED]"]}  # noqa: E731
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(transform)])
    chunks = _stream_chunks()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await PipelineExecutor.execute_steps(
            steps=[PipelineStep(guardrail="gr-post", on_pass="allow", on_fail="block")],
            mode="post_call",
            data={"metadata": {}},
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            call_type="acompletion",
            policy_name="response-governance",
            streaming_chunks=chunks,
            endpoint_translation=NoWriteBackTranslation(),
        )

    assert result.terminal_action == "allow"
    assert [chunk.choices[0].delta.content for chunk in chunks] == ["hello ", "world"]
    assert any("'gr-post'" in message and "discarded" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_per_chunk_streaming_hook_skips_pipeline_managed_guardrail(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}

    class RecordingGuardrail(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict, response):
            seen[self.guardrail_name] = seen.get(self.guardrail_name, 0) + 1
            return None

    class UnifiedRecordingGuardrail(RecordingGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            return inputs

    managed = UnifiedRecordingGuardrail(
        guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=True
    )
    free = RecordingGuardrail(guardrail_name="gr-free", event_hook=GuardrailEventHooks.post_call, default_on=True)
    monkeypatch.setattr(litellm, "callbacks", [managed, free])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    result = await proxy_logging.async_post_call_streaming_hook(
        data=data,
        response=_stream_chunks()[0],
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
    )

    assert result is not None
    assert seen.get("gr-post") is None
    assert seen["gr-free"] == 1


@pytest.mark.asyncio
async def test_per_chunk_streaming_hook_runs_guardrail_whose_pipeline_cannot_stream(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    seen: Dict[str, Any] = {}

    class ChunkHookGuardrail(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict, response):
            seen["count"] = seen.get("count", 0) + 1
            seen["response"] = response
            return None

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [ChunkHookGuardrail(guardrail_name="gr-post", event_hook=GuardrailEventHooks.post_call, default_on=True)],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    result = await proxy_logging.async_post_call_streaming_hook(
        data=data,
        response=_stream_chunks()[0],
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
    )

    assert result is not None
    assert seen["count"] == 1
    assert seen["response"] == "hello "


def _mask_tool_call_arguments(inputs: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tool_calls": [
            {
                "id": stream_item_field(tool_call, "id"),
                "type": "function",
                "function": {
                    "name": stream_item_field(stream_item_field(tool_call, "function"), "name"),
                    "arguments": '{"fruit": "[MASKED]"}',
                },
            }
            for tool_call in inputs.get("tool_calls", [])
        ]
    }


def _anthropic_tool_use_sse_chunks() -> List[bytes]:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "m",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup_fruit", "input": {}},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"fruit": "persim'},
            },
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": 'mon"}'}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in events]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_delivers_tool_use_rewrite_on_anthropic_sse(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(_mask_tool_call_arguments)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
            response=_async_chunk_iter(_anthropic_tool_use_sse_chunks()),
            request_data=data,
        )
    ]

    raw = b"".join(delivered).decode()
    assert '{\\"fruit\\": \\"[MASKED]\\"}' in raw
    assert "persim" not in raw
    assert '"name": "lookup_fruit"' in raw and '"id": "toolu_1"' in raw
    assert '"stop_reason": "tool_use"' in raw
    assert raw.count("event: content_block_delta") == 2


def _responses_function_call_events() -> List[Dict[str, Any]]:
    def item(arguments: str, status: str) -> Dict[str, Any]:
        return {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup_fruit",
            "arguments": arguments,
            "status": status,
        }

    return [
        {"type": "response.output_item.added", "output_index": 0, "item": item("", "in_progress")},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0, "delta": '{"fruit":'},
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "output_index": 0,
            "delta": ' "persimmon"}',
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "output_index": 0,
            "arguments": '{"fruit": "persimmon"}',
        },
        {"type": "response.output_item.done", "output_index": 0, "item": item('{"fruit": "persimmon"}', "completed")},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "created_at": 1,
                "model": "m",
                "output": [item('{"fruit": "persimmon"}', "completed")],
                "status": "completed",
            },
        },
    ]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_delivers_function_call_rewrite_on_responses_events(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(_mask_tool_call_arguments)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    delivered = [
        item
        async for item in proxy_logging.async_post_call_streaming_iterator_hook(
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/responses"),
            response=_async_chunk_iter(_responses_function_call_events()),
            request_data=data,
        )
    ]

    assert [event["type"] for event in delivered] == [event["type"] for event in _responses_function_call_events()]
    assert [event["delta"] for event in delivered if event["type"] == "response.function_call_arguments.delta"] == [
        '{"fruit": "[MASKED]"}',
        "",
    ]
    assert delivered[3]["arguments"] == '{"fruit": "[MASKED]"}'
    assert delivered[4]["item"]["arguments"] == '{"fruit": "[MASKED]"}'
    assert delivered[5]["response"]["output"][0]["arguments"] == '{"fruit": "[MASKED]"}'
    assert "persimmon" not in json.dumps(delivered)


def _drop_tool_calls(inputs: Dict[str, Any]) -> Dict[str, Any]:
    return {"tool_calls": []}


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_discards_dropped_tool_call_on_chat_chunks(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(_drop_tool_calls)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
                response=_async_chunk_iter(_tool_call_stream_chunks()),
                request_data=data,
            )
        ]

    assert delivered[0].choices[0].delta.tool_calls[0].function.arguments == '{"ssn": "123"}'
    assert delivered[1].choices[0].finish_reason == "tool_calls"
    assert any("'gr-post'" in message and "discarded" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_discards_dropped_tool_call_on_anthropic_sse(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(_drop_tool_calls)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
                response=_async_chunk_iter(_anthropic_tool_use_sse_chunks()),
                request_data=data,
            )
        ]

    assert delivered == _anthropic_tool_use_sse_chunks()
    assert any("'gr-post'" in message and "discarded" in message for message in _warnings(caplog))


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_discards_dropped_tool_call_on_responses_events(
    proxy_logging, make_user_api_key_auth, monkeypatch, caplog
):
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(_drop_tool_calls)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(request_route="/v1/responses"),
                response=_async_chunk_iter(_responses_function_call_events()),
                request_data=data,
            )
        ]

    assert delivered == _responses_function_call_events()
    assert any("'gr-post'" in message and "discarded" in message for message in _warnings(caplog))


class _RaisingAcloseIterator:
    """Non-generator async iterator whose aclose raises after the stream ended."""

    def __init__(self, response: AsyncGenerator[Any, None]) -> None:
        self._response = response

    def __aiter__(self) -> "_RaisingAcloseIterator":
        return self

    async def __anext__(self) -> Any:
        return await self._response.__anext__()

    async def aclose(self) -> None:
        raise RuntimeError("cleanup failed")


class RaisingAcloseCallback(CustomLogger):
    """Iterator hook returning a non-generator async iterator whose aclose raises."""

    def async_post_call_streaming_iterator_hook(  # pyright: ignore[reportIncompatibleMethodOverride]  # a custom async iterator worked before aclose handling
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncGenerator[Any, None],
        request_data: dict[str, object],
    ) -> _RaisingAcloseIterator:
        return _RaisingAcloseIterator(response)


@pytest.mark.asyncio
async def test_streaming_iterator_hook_pipeline_releases_buffered_content_when_a_callback_aclose_raises(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_rewriting_stream_guardrail(lambda inputs: {}), RaisingAcloseCallback()])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(stream=True)
    chunks = _tool_call_stream_chunks()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered = [
            item
            async for item in proxy_logging.async_post_call_streaming_iterator_hook(
                user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
                response=_async_chunk_iter(chunks),
                request_data=data,
            )
        ]

    assert [chunk.model_dump() for chunk in delivered] == [chunk.model_dump() for chunk in chunks]
    assert any(
        "RaisingAcloseCallback" in message and "RuntimeError" in message and "cleanup failed" not in message
        for message in _warnings(caplog)
    )


# ---------------------------------------------------------------------------
# detect-only post_call pipelines streaming live (streaming_buffer_until_moderated: false)
# ---------------------------------------------------------------------------


_DETECT_ONLY_STEP: PipelineStep = PipelineStep(guardrail="gr-post", on_pass="allow", on_fail="next")


def _live_scan_guardrail(
    seen: Dict[str, Any],
    *,
    guardrail_name: str = "gr-post",
    buffer_until_moderated: bool | None = False,
    mask_response_content: bool = False,
    rewrite: str | None = None,
    raises: Exception | None = None,
) -> CustomGuardrail:
    class LiveScanGuardrail(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            seen["count"] = seen.get("count", 0) + 1
            seen["texts"] = list(inputs.get("texts") or [])
            if raises is not None:
                raise raises
            if rewrite is not None:
                return {**inputs, "texts": [rewrite]}
            return inputs

    guardrail = LiveScanGuardrail(
        guardrail_name=guardrail_name,
        event_hook=GuardrailEventHooks.post_call,
        default_on=False,
        mask_response_content=mask_response_content,
    )
    if buffer_until_moderated is not None:
        guardrail.streaming_buffer_until_moderated = buffer_until_moderated
    return guardrail


def _delta_contents(chunks: List[Any]) -> List[tuple[str | None, str | None]]:
    return [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) for chunk in chunks]


def _post_call_statuses(data: Dict[str, Any]) -> List[str]:
    return [str(entry.get("guardrail_status")) for entry in recorded_guardrail_information(data)]


async def _deliver_with_scan_counts(
    proxy_logging: ProxyLogging, user_api_key_dict: UserAPIKeyAuth, data: Dict[str, Any], seen: Dict[str, Any]
) -> tuple[List[Any], List[int]]:
    delivered: List[Any] = []
    scans_before_delivery: List[int] = []
    async for item in proxy_logging.async_post_call_streaming_iterator_hook(
        user_api_key_dict=user_api_key_dict, response=_async_chunk_iter(_stream_chunks()), request_data=data
    ):
        delivered.append(item)
        scans_before_delivery.append(seen.get("count", 0))
    return delivered, scans_before_delivery


@pytest.mark.asyncio
async def test_streaming_iterator_hook_live_pipeline_releases_every_chunk_before_the_end_of_stream_scan(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(step=_DETECT_ONLY_STEP, stream=True)

    delivered, scans_before_delivery = await _deliver_with_scan_counts(
        proxy_logging, make_user_api_key_auth(request_route="/v1/chat/completions"), data, seen
    )

    assert scans_before_delivery == [0, 0]
    assert _delta_contents(delivered) == [("hello ", None), ("world", "stop")]
    assert seen["count"] == 1
    assert seen["texts"] == ["hello world"]
    assert _post_call_statuses(data) == ["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "guardrail_kwargs"),
    (
        pytest.param(PipelineStep(guardrail="gr-post", on_pass="allow", on_fail="block"), {}, id="on_fail-block"),
        pytest.param(
            PipelineStep(guardrail="gr-post", on_pass="allow", on_fail="next", on_error="block"),
            {},
            id="on_error-block",
        ),
        pytest.param(
            PipelineStep(guardrail="gr-post", on_pass="allow", on_fail="modify_response"),
            {},
            id="on_fail-modify_response",
        ),
        pytest.param(_DETECT_ONLY_STEP, {"buffer_until_moderated": None}, id="flag-unset"),
        pytest.param(_DETECT_ONLY_STEP, {"buffer_until_moderated": True}, id="flag-true"),
        pytest.param(_DETECT_ONLY_STEP, {"mask_response_content": True}, id="mask-response-content"),
    ),
)
async def test_streaming_iterator_hook_pipeline_keeps_buffering_unless_a_detect_only_step_opted_out(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    step: PipelineStep,
    guardrail_kwargs: Dict[str, Any],
) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen, **guardrail_kwargs)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(step=step, stream=True)

    delivered, scans_before_delivery = await _deliver_with_scan_counts(
        proxy_logging, make_user_api_key_auth(request_route="/v1/chat/completions"), data, seen
    )

    assert scans_before_delivery == [1, 1]
    assert _delta_contents(delivered) == [("hello ", None), ("world", "stop")]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_live_pipeline_discards_each_rewrite_before_the_next_step_scans(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_seen: Final[Dict[str, Any]] = {}
    second_seen: Final[Dict[str, Any]] = {}
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _live_scan_guardrail(first_seen, guardrail_name="gr-first", rewrite="hello [MASKED]"),
            _live_scan_guardrail(second_seen, guardrail_name="gr-second"),
        ],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    pipeline: Final = GuardrailPipeline(
        mode="post_call",
        steps=[
            PipelineStep(guardrail="gr-first", on_pass="next", on_fail="next"),
            PipelineStep(guardrail="gr-second", on_pass="allow", on_fail="next"),
        ],
    )
    data: Final = _post_call_pipeline_data(stream=True)
    data["metadata"]["_guardrail_pipelines"] = [("response-governance", pipeline)]
    data["metadata"]["_pipeline_managed_guardrails"] = {"gr-first", "gr-second"}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delivered, scans_before_delivery = await _deliver_with_scan_counts(
            proxy_logging, make_user_api_key_auth(request_route="/v1/chat/completions"), data, second_seen
        )

    assert scans_before_delivery == [0, 0]
    assert _delta_contents(delivered) == [("hello ", None), ("world", "stop")]
    assert first_seen["texts"] == ["hello world"]
    assert second_seen["texts"] == ["hello world"]
    assert any(
        "'gr-first'" in message and "already received the stream live" in message and "discarded" in message
        for message in _warnings(caplog)
    )


@pytest.mark.asyncio
async def test_streaming_iterator_hook_live_pipeline_scans_what_a_disconnected_client_received(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(step=_DETECT_ONLY_STEP, stream=True)
    stream = proxy_logging.async_post_call_streaming_iterator_hook(
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
        response=_async_chunk_iter(_stream_chunks()),
        request_data=data,
    )

    first = await stream.__anext__()
    await stream.aclose()

    assert first.choices[0].delta.content == "hello "
    assert seen["texts"] == ["hello "]
    assert _post_call_statuses(data) == ["success"]


@pytest.mark.asyncio
async def test_streaming_iterator_hook_live_pipeline_records_a_scan_that_failed_after_the_client_disconnected(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen, raises=RuntimeError("scanner down"))])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data = _post_call_pipeline_data(step=_DETECT_ONLY_STEP, stream=True)
    stream = proxy_logging.async_post_call_streaming_iterator_hook(
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
        response=_async_chunk_iter(_stream_chunks()),
        request_data=data,
    )

    await stream.__anext__()
    await stream.aclose()

    assert seen["count"] == 1
    assert _post_call_statuses(data) == ["guardrail_failed_to_respond"]


async def _provider_error_after_first_chunk(chunks: List[Any]) -> AsyncGenerator[Any, None]:
    yield chunks[0]
    raise RuntimeError("provider dropped the stream")


@pytest.mark.asyncio
async def test_streaming_iterator_hook_live_pipeline_scans_what_the_client_received_before_a_provider_error(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Final[Dict[str, Any]] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen)])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)
    data: Final = _post_call_pipeline_data(step=_DETECT_ONLY_STEP, stream=True)
    stream: Final = proxy_logging.async_post_call_streaming_iterator_hook(
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
        response=_provider_error_after_first_chunk(_stream_chunks()),
        request_data=data,
    )

    first: Final = await stream.__anext__()
    with pytest.raises(RuntimeError, match="provider dropped the stream"):
        await stream.__anext__()

    assert first.choices[0].delta.content == "hello "
    assert seen["texts"] == ["hello "]
    assert _post_call_statuses(data) == ["success"]


class _EndingRaisesTranslation(OpenAIChatCompletionsHandler):
    def released_stream_as_ended(self, responses_so_far):
        raise RuntimeError("synthetic translation failure")


@pytest.mark.asyncio
async def test_live_pipeline_disconnect_scan_that_cannot_run_records_every_step_guardrail_as_failed(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(litellm, "callbacks", [_live_scan_guardrail(seen)])
    data = _post_call_pipeline_data(step=_DETECT_ONLY_STEP, stream=True)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_logging._scan_pipeline_stream_cut_short(
            released=_stream_chunks()[:1],
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
            request_data=data,
            pipelines=tuple(data["metadata"]["_guardrail_pipelines"]),
            translation=("completion", _EndingRaisesTranslation()),
        )

    assert seen.get("count") is None
    assert _post_call_statuses(data) == ["guardrail_failed_to_respond"]
    assert any("cut short" in message and "RuntimeError" in message for message in _warnings(caplog))


def _fresh_prometheus_logger() -> PrometheusLogger:
    from prometheus_client import REGISTRY

    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # test registry reset
        REGISTRY.unregister(collector)
    return PrometheusLogger()


def _guardrail_action_sample(
    *,
    guardrail_name: str,
    action: str,
    team_alias: str,
    hook_type: str,
    pattern_name: str | None = None,
    api_key_alias: str | None = None,
) -> float | None:
    from prometheus_client import REGISTRY

    labels: dict[str, str] = {
        "guardrail_name": guardrail_name,
        "action": action,
        "team_alias": team_alias,
        "hook_type": hook_type,
    }
    if pattern_name is not None:
        labels["pattern_name"] = pattern_name
    if api_key_alias is not None:
        labels["api_key_alias"] = api_key_alias
    return REGISTRY.get_sample_value("litellm_guardrail_actions_total", labels)


@pytest.mark.asyncio
async def test_pre_call_action_counter_agrees_with_the_recorded_verdict(
    proxy_logging: ProxyLogging, make_user_api_key_auth: Callable[..., UserAPIKeyAuth], monkeypatch: pytest.MonkeyPatch
) -> None:
    class ExampleFilter(CustomGuardrail):
        @log_guardrail_information
        async def async_pre_call_hook(
            self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
        ) -> dict[str, object]:
            return {**data, "messages": [{"role": "user", "content": "allowed"}]}

    guardrail: Final = ExampleFilter(
        guardrail_name="example-filter", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    monkeypatch.setattr(litellm, "callbacks", [_fresh_prometheus_logger(), guardrail])
    auth: Final = make_user_api_key_auth(team_alias="example-team")
    for message, verdict, action in (("replace me", "mask", "masked"), ("allowed", "allow", "passed")):
        result: Final = await proxy_logging.pre_call_hook(
            user_api_key_dict=auth,
            data={"model": "example", "messages": [{"role": "user", "content": message}], "metadata": {}},
            call_type="completion",
        )
        assert result is not None
        assert [entry.get("guardrail_response") for entry in recorded_guardrail_information(result)] == [verdict]
        assert (
            _guardrail_action_sample(
                guardrail_name="example-filter", action=action, team_alias="example-team", hook_type="pre_call"
            )
            == 1.0
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sanitized_text", "on_flagged_action", "expected_action"),
    [("replacement", "block", "masked"), (None, "block", "blocked"), (None, "monitor", "flagged")],
)
async def test_cisco_pre_call_counts_the_action_taken_on_a_redaction_verdict(
    proxy_logging: ProxyLogging,
    monkeypatch: pytest.MonkeyPatch,
    sanitized_text: str | None,
    on_flagged_action: str,
    expected_action: str,
) -> None:
    from tests.unit.proxy.guardrails.guardrail_hooks._cisco_ai_defense_test_utils import (
        _make_guardrail,
        _patch_inspection_post,
        _redact_response,
    )

    guardrail: Final = _make_guardrail(name="cisco-example", on_flagged_action=on_flagged_action)
    monkeypatch.setattr(litellm, "callbacks", [_fresh_prometheus_logger(), guardrail])
    data: Final = {"model": "example", "messages": [{"role": "user", "content": "original"}], "metadata": {}}
    verdict: Final = _redact_response(sanitized_text=sanitized_text, rules=({"entity_types": ["Example"]},))
    with _patch_inspection_post(guardrail, AsyncMock(return_value=verdict)):
        with pytest.raises(HTTPException) if expected_action == "blocked" else nullcontext():
            await proxy_logging.pre_call_hook(user_api_key_dict=UserAPIKeyAuth(), data=data, call_type="completion")

    assert data["messages"] == [{"role": "user", "content": sanitized_text or "original"}]
    assert (
        _guardrail_action_sample(
            guardrail_name="cisco-example", action=expected_action, team_alias="", hook_type="pre_call"
        )
        == 1.0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_prometheus", [False, True])
async def test_logging_guardrail_skips_content_comparisons_when_the_action_counter_is_disabled(
    monkeypatch: pytest.MonkeyPatch, with_prometheus: bool
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging, _LogHookRun

    class LoggedResult:
        def __init__(self) -> None:
            self.formatted = False

        def __repr__(self) -> str:
            self.formatted = True
            return "example result"

    class CustomMask(CustomGuardrail):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            return kwargs, "masked"

    guardrail: Final = CustomMask(
        guardrail_name="example-filter", event_hook=GuardrailEventHooks.logging_only, default_on=True
    )
    monkeypatch.setattr(litellm, "prometheus_exclude_metrics", ["litellm_guardrail_actions_total"])
    monkeypatch.setattr(
        litellm, "callbacks", [_fresh_prometheus_logger(), guardrail] if with_prometheus else [guardrail]
    )
    logger: Final = Logging(
        model="example",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="example",
        function_id="test",
    )
    original: Final = LoggedResult()
    run: Final = _LogHookRun(details=logger.model_call_details, result=original)
    await logger._async_logging_hook(run, guardrail)
    assert run.result == "masked"
    assert not original.formatted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "mask_verdict"),
    [("success", False), ("guardrail_intervened", False), ("guardrail_intervened", True)],
)
async def test_guardrail_action_metric_records_masked_patterns_and_caller_aliases(
    monkeypatch: pytest.MonkeyPatch, status: str, mask_verdict: bool
) -> None:
    monkeypatch.setattr(
        litellm,
        "prometheus_guardrail_action_include_labels",
        ["pattern_name", "api_key_alias"],
    )
    prom = _fresh_prometheus_logger()
    monkeypatch.setattr(litellm, "callbacks", [prom])
    request_data: dict[str, object] = {
        "metadata": {
            "user_api_key_team_alias": "security-team",
            "user_api_key_alias": "ci-key",
        }
    }

    async def task() -> dict[str, object]:
        meta = request_data["metadata"]
        assert isinstance(meta, dict)
        meta["standard_logging_guardrail_information"] = [
            {
                "guardrail_name": "secret-redaction",
                "guardrail_status": status,
                "masked_entity_count": {} if mask_verdict else {"aws_access_key": 2, "github_token": 1},
                "guardrail_response": "mask" if mask_verdict else [],
            }
        ]
        return {"ok": True}

    cb = CustomGuardrail(guardrail_name="secret-redaction")
    await ProxyLogging._run_guardrail_with_metrics(
        callback=cb,
        coro=task(),
        hook_type="pre_call",
        request_data=request_data,
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="secret-redaction",
            action="masked",
            pattern_name="" if mask_verdict else "aws_access_key,github_token",
            team_alias="security-team",
            api_key_alias="ci-key",
            hook_type="pre_call",
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_distinguishes_blocked_passed_flagged_and_error(
    monkeypatch: pytest.MonkeyPatch,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
) -> None:
    prom = _fresh_prometheus_logger()
    monkeypatch.setattr(litellm, "callbacks", [prom])
    user_auth = make_user_api_key_auth(team_alias="platform", key_alias="gateway-key")
    cb = CustomGuardrail(guardrail_name="content-filter")

    blocked_data: dict[str, object] = {"metadata": {}}

    async def block_task() -> None:
        meta = blocked_data["metadata"]
        assert isinstance(meta, dict)
        meta["standard_logging_guardrail_information"] = [
            {
                "guardrail_name": "content-filter",
                "guardrail_status": "guardrail_intervened",
                "masked_entity_count": {},
                "guardrail_response": [{"type": "pattern", "pattern_name": "stripe_key", "action": "BLOCK"}],
            }
        ]
        raise HTTPException(status_code=400, detail={"error": "blocked"})

    with pytest.raises(HTTPException):
        await ProxyLogging._run_guardrail_with_metrics(
            callback=cb,
            coro=block_task(),
            hook_type="during_call",
            request_data=blocked_data,
            user_api_key_dict=user_auth,
        )

    assert (
        _guardrail_action_sample(
            guardrail_name="content-filter",
            action="blocked",
            team_alias="platform",
            hook_type="during_call",
        )
        == 1.0
    )

    passed_data: dict[str, object] = {"metadata": {}}

    async def pass_task() -> dict[str, object]:
        meta = passed_data["metadata"]
        assert isinstance(meta, dict)
        meta["standard_logging_guardrail_information"] = [
            {
                "guardrail_name": "content-filter",
                "guardrail_status": "success",
                "masked_entity_count": {},
                "guardrail_response": [],
            }
        ]
        return {"ok": True}

    await ProxyLogging._run_guardrail_with_metrics(
        callback=cb,
        coro=pass_task(),
        hook_type="post_call",
        request_data=passed_data,
        user_api_key_dict=user_auth,
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="content-filter",
            action="passed",
            team_alias="platform",
            hook_type="post_call",
        )
        == 1.0
    )

    flagged_data: dict[str, object] = {"metadata": {}}

    async def flagged_task() -> dict[str, object]:
        meta = flagged_data["metadata"]
        assert isinstance(meta, dict)
        meta["standard_logging_guardrail_information"] = [
            {
                "guardrail_name": "content-filter",
                "guardrail_status": "guardrail_flagged",
                "masked_entity_count": {},
                "guardrail_response": [{"type": "pattern", "pattern_name": "aws_access_key", "action": "BLOCK"}],
            }
        ]
        return {"ok": True}

    await ProxyLogging._run_guardrail_with_metrics(
        callback=cb,
        coro=flagged_task(),
        hook_type="pre_call",
        request_data=flagged_data,
        user_api_key_dict=user_auth,
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="content-filter",
            action="flagged",
            team_alias="platform",
            hook_type="pre_call",
        )
        == 1.0
    )

    error_data: dict[str, object] = {"metadata": {}}

    async def error_task() -> None:
        raise RuntimeError("guardrail upstream timeout")

    with pytest.raises(RuntimeError):
        await ProxyLogging._run_guardrail_with_metrics(
            callback=cb,
            coro=error_task(),
            hook_type="pre_call",
            request_data=error_data,
            user_api_key_dict=user_auth,
        )

    assert (
        _guardrail_action_sample(
            guardrail_name="content-filter",
            action="error",
            team_alias="platform",
            hook_type="pre_call",
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_isolates_concurrent_during_call_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "prometheus_guardrail_action_include_labels", ["pattern_name"])
    prom = _fresh_prometheus_logger()
    monkeypatch.setattr(litellm, "callbacks", [prom])
    shared_data: dict[str, object] = {
        "metadata": {
            "user_api_key_team_alias": "ml-team",
            "user_api_key_alias": "ml-key",
            "standard_logging_guardrail_information": [],
        }
    }

    async def masking_guardrail() -> None:
        meta = shared_data["metadata"]
        assert isinstance(meta, dict)
        entries = meta["standard_logging_guardrail_information"]
        assert isinstance(entries, list)
        entries.append(
            {
                "guardrail_name": "masker",
                "guardrail_status": "success",
                "masked_entity_count": {"aws_access_key": 1},
                "guardrail_response": [],
            }
        )

    async def clean_guardrail() -> None:
        meta = shared_data["metadata"]
        assert isinstance(meta, dict)
        entries = meta["standard_logging_guardrail_information"]
        assert isinstance(entries, list)
        entries.append(
            {
                "guardrail_name": "clean-checker",
                "guardrail_status": "success",
                "masked_entity_count": {},
                "guardrail_response": [],
            }
        )

    await asyncio.gather(
        ProxyLogging._run_guardrail_with_metrics(
            callback=CustomGuardrail(guardrail_name="masker"),
            coro=masking_guardrail(),
            hook_type="during_call",
            request_data=shared_data,
        ),
        ProxyLogging._run_guardrail_with_metrics(
            callback=CustomGuardrail(guardrail_name="clean-checker"),
            coro=clean_guardrail(),
            hook_type="during_call",
            request_data=shared_data,
        ),
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="masker",
            action="masked",
            pattern_name="aws_access_key",
            team_alias="ml-team",
            hook_type="during_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="clean-checker",
            action="passed",
            pattern_name="",
            team_alias="ml-team",
            hook_type="during_call",
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_records_streaming_redaction_and_ignores_upstream_failure(
    monkeypatch: pytest.MonkeyPatch,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
) -> None:
    prom = _fresh_prometheus_logger()
    monkeypatch.setattr(litellm, "callbacks", [prom])
    user_auth = make_user_api_key_auth(team_alias="stream-team", key_alias="stream-key")
    cb = CustomGuardrail(guardrail_name="stream-redactor")
    request_data: dict[str, object] = {"metadata": {}}

    async def upstream_chunks() -> AsyncGenerator[str, None]:
        yield "hello"

    async def masking_stream_hook(*, response: AsyncIterable[str]) -> AsyncGenerator[str, None]:
        async for chunk in response:
            meta = request_data["metadata"]
            assert isinstance(meta, dict)
            meta["standard_logging_guardrail_information"] = [
                {
                    "guardrail_name": "stream-redactor",
                    "guardrail_status": "success",
                    "masked_entity_count": {"email": 1},
                    "guardrail_response": [],
                }
            ]
            yield chunk

    collected = [
        chunk
        async for chunk in ProxyLogging._wrap_streaming_iterator_with_enrichment(
            cb,
            upstream_chunks(),
            masking_stream_hook,
            request_data=request_data,
            user_api_key_dict=user_auth,
        )
    ]
    assert collected == ["hello"]
    assert (
        _guardrail_action_sample(
            guardrail_name="stream-redactor",
            action="masked",
            team_alias="stream-team",
            hook_type="post_call",
        )
        == 1.0
    )

    async def failing_upstream() -> AsyncGenerator[str, None]:
        raise RuntimeError("upstream reset")
        yield ""

    async def passthrough_hook(*, response: AsyncIterable[str]) -> AsyncGenerator[str, None]:
        async for chunk in response:
            yield chunk

    with pytest.raises(RuntimeError, match="upstream reset"):
        async for _ in ProxyLogging._wrap_streaming_iterator_with_enrichment(
            cb,
            failing_upstream(),
            passthrough_hook,
            request_data={"metadata": {}},
            user_api_key_dict=user_auth,
        ):
            pass

    assert (
        _guardrail_action_sample(
            guardrail_name="stream-redactor",
            action="error",
            team_alias="stream-team",
            hook_type="post_call",
        )
        is None
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_classifies_bedrock_masking_without_masked_entity_count(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(
        litellm,
        "prometheus_guardrail_action_include_labels",
        ["pattern_name", "api_key_alias"],
    )
    prom_logger = _fresh_prometheus_logger()

    class BedrockAnonymizingGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            data["metadata"]["standard_logging_guardrail_information"] = [
                {
                    "guardrail_name": "bedrock-pii",
                    "guardrail_status": "success",
                    "guardrail_response": {
                        "action": "GUARDRAIL_INTERVENED",
                        "assessments": [
                            {
                                "sensitiveInformationPolicy": {
                                    "piiEntities": [{"type": "EMAIL", "action": "ANONYMIZED"}],
                                    "regexes": [{"name": "corp_token", "action": "ANONYMIZED"}],
                                }
                            }
                        ],
                    },
                }
            ]
            return data

    cb = BedrockAnonymizingGuardrail(
        guardrail_name="bedrock-pii",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(team_alias="sec-team", key_alias="sec-key"),
        data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
        call_type="completion",
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="bedrock-pii",
            action="masked",
            pattern_name="EMAIL,corp_token",
            team_alias="sec-team",
            api_key_alias="sec-key",
            hook_type="pre_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="bedrock-pii",
            action="passed",
            pattern_name="",
            team_alias="sec-team",
            api_key_alias="sec-key",
            hook_type="pre_call",
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 408, 429])
async def test_guardrail_action_metric_counts_provider_http_errors_as_error_not_blocked(
    proxy_logging, make_user_api_key_auth, monkeypatch, status_code: int
):
    prom_logger = _fresh_prometheus_logger()

    class FailingServiceGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            raise HTTPException(status_code=status_code, detail="upstream provider error")

    cb = FailingServiceGuardrail(
        guardrail_name=f"svc-err-{status_code}",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    with pytest.raises(HTTPException):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(team_alias="ops-team"),
            data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
            call_type="completion",
        )

    assert (
        _guardrail_action_sample(
            guardrail_name=f"svc-err-{status_code}",
            action="error",
            team_alias="ops-team",
            hook_type="pre_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name=f"svc-err-{status_code}",
            action="blocked",
            team_alias="ops-team",
            hook_type="pre_call",
        )
        is None
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_counts_string_rejection_on_completion_as_blocked(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.exceptions import RejectedRequestError

    prom_logger = _fresh_prometheus_logger()

    class StringRejectingGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return "blocked by policy"

    cb = StringRejectingGuardrail(
        guardrail_name="str-reject",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    with pytest.raises(RejectedRequestError):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(team_alias="policy-team"),
            data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
            call_type="completion",
        )

    assert (
        _guardrail_action_sample(
            guardrail_name="str-reject",
            action="blocked",
            team_alias="policy-team",
            hook_type="pre_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="str-reject",
            action="error",
            team_alias="policy-team",
            hook_type="pre_call",
        )
        is None
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_counts_fail_open_failure_status_as_error(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    prom_logger = _fresh_prometheus_logger()

    class FailOpenGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            data["metadata"]["standard_logging_guardrail_information"] = [
                {
                    "guardrail_name": "fail-open-gr",
                    "guardrail_status": "guardrail_failed_to_respond",
                    "guardrail_response": [],
                }
            ]
            return data

    cb = FailOpenGuardrail(
        guardrail_name="fail-open-gr",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(team_alias="resilient-team"),
        data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
        call_type="completion",
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="fail-open-gr",
            action="error",
            team_alias="resilient-team",
            hook_type="pre_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="fail-open-gr",
            action="passed",
            team_alias="resilient-team",
            hook_type="pre_call",
        )
        is None
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_skips_cancelled_runs(proxy_logging, make_user_api_key_auth, monkeypatch):
    prom_logger = _fresh_prometheus_logger()

    class CancelledGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            raise asyncio.CancelledError

    cb = CancelledGuardrail(
        guardrail_name="cancelled-gr",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    with pytest.raises(asyncio.CancelledError):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(team_alias="cancel-team"),
            data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
            call_type="completion",
        )

    assert (
        _guardrail_action_sample(
            guardrail_name="cancelled-gr",
            action="passed",
            team_alias="cancel-team",
            hook_type="pre_call",
        )
        is None
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_emits_for_policy_pipeline_steps(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    prom_logger = _fresh_prometheus_logger()

    class PipelineMaskingGuardrail(CustomGuardrail):
        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            data["metadata"]["standard_logging_guardrail_information"] = [
                {
                    "guardrail_name": "gr-post",
                    "guardrail_status": "success",
                    "masked_entity_count": {"api_key": 1},
                    "guardrail_response": [],
                }
            ]
            return None

    cb = PipelineMaskingGuardrail(
        guardrail_name="gr-post",
        event_hook=GuardrailEventHooks.post_call,
        default_on=False,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    await proxy_logging.post_call_success_hook(
        data=_post_call_pipeline_data(),
        response=litellm.ModelResponse(),
        user_api_key_dict=make_user_api_key_auth(team_alias="pipeline-team"),
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="gr-post",
            action="masked",
            team_alias="pipeline-team",
            hook_type="post_call",
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_counts_non_raising_bedrock_streaming_block_as_blocked(
    make_user_api_key_auth, monkeypatch
):
    prom_logger = _fresh_prometheus_logger()
    monkeypatch.setattr(litellm, "callbacks", [prom_logger])

    user_auth = make_user_api_key_auth(team_alias="stream-block-team")
    cb = CustomGuardrail(guardrail_name="bedrock-stream-block")
    request_data: dict[str, object] = {"metadata": {}}

    async def upstream_chunks() -> AsyncGenerator[str, None]:
        yield "blocked output"

    async def blocking_stream_hook(*, response: AsyncIterable[str]) -> AsyncGenerator[str, None]:
        async for chunk in response:
            meta = request_data["metadata"]
            assert isinstance(meta, dict)
            meta["standard_logging_guardrail_information"] = [
                {
                    "guardrail_name": "bedrock-stream-block",
                    "guardrail_status": "guardrail_intervened",
                    "guardrail_response": {"action": "GUARDRAIL_INTERVENED"},
                }
            ]
            yield chunk

    collected = [
        chunk
        async for chunk in ProxyLogging._wrap_streaming_iterator_with_enrichment(
            cb,
            upstream_chunks(),
            blocking_stream_hook,
            request_data=request_data,
            user_api_key_dict=user_auth,
        )
    ]
    assert collected == ["blocked output"]
    assert (
        _guardrail_action_sample(
            guardrail_name="bedrock-stream-block",
            action="blocked",
            team_alias="stream-block-team",
            hook_type="post_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="bedrock-stream-block",
            action="masked",
            team_alias="stream-block-team",
            hook_type="post_call",
        )
        is None
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_emits_pre_mcp_call_and_during_mcp_call_hook_types(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    prom_logger = _fresh_prometheus_logger()

    class McpGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return data

        async def async_moderation_hook(self, data, user_api_key_dict, call_type):
            return data

    pre_cb = McpGuardrail(
        guardrail_name="mcp-pre-gr",
        event_hook=GuardrailEventHooks.pre_mcp_call,
        default_on=True,
    )
    during_cb = McpGuardrail(
        guardrail_name="mcp-during-gr",
        event_hook=GuardrailEventHooks.during_mcp_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, pre_cb, during_cb])

    user_auth = make_user_api_key_auth(team_alias="mcp-team")
    data: dict[str, object] = {"metadata": {}}
    await proxy_logging._process_guardrail_callback(
        callback=pre_cb,
        data=data,
        user_api_key_dict=user_auth,
        call_type="call_mcp_tool",
        event_type=GuardrailEventHooks.pre_call,
    )
    await proxy_logging._run_during_call_guardrail(
        callback=during_cb,
        data=data,
        user_api_key_dict=user_auth,
        user_api_key_auth_dict=user_auth,
        call_type="call_mcp_tool",
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="mcp-pre-gr",
            action="passed",
            team_alias="mcp-team",
            hook_type="pre_mcp_call",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="mcp-during-gr",
            action="passed",
            team_alias="mcp-team",
            hook_type="during_mcp_call",
        )
        == 1.0
    )


def test_guardrail_action_metric_classifies_modify_response_exception_as_blocked():
    exc = ModifyResponseException(
        message="Violated guardrail policy",
        model="bedrock-guardrail",
        request_data={},
        guardrail_name="bedrock-custom-reply",
    )
    action, patterns = ProxyLogging._extract_guardrail_action_and_patterns(
        guardrail_name="bedrock-custom-reply",
        new_entries=(),
        status="error",
        exc=exc,
    )
    assert action == "blocked"
    assert patterns == ("",)


def test_guardrail_action_metric_extracts_presidio_and_bedrock_block_patterns():
    from litellm.exceptions import BlockedPiiEntityError

    presidio_exc = BlockedPiiEntityError(entity_type="US_SSN", guardrail_name="presidio-block")
    presidio_action, presidio_patterns = ProxyLogging._extract_guardrail_action_and_patterns(
        guardrail_name="presidio-block",
        new_entries=(),
        status="error",
        exc=presidio_exc,
    )
    assert presidio_action == "blocked"
    assert presidio_patterns == ("US_SSN",)

    bedrock_entry = {
        "guardrail_name": "bedrock-block",
        "guardrail_status": "guardrail_intervened",
        "guardrail_response": {
            "action": "GUARDRAIL_INTERVENED",
            "assessments": [
                {
                    "topicPolicy": {"topics": [{"name": "financial-advice", "action": "BLOCKED"}]},
                    "contentPolicy": {"filters": [{"type": "HATE", "action": "BLOCKED"}]},
                    "wordPolicy": {"customWords": [{"match": "example input text", "action": "BLOCKED"}]},
                }
            ],
        },
    }
    bedrock_exc = ModifyResponseException(
        message="Violated guardrail policy",
        model="bedrock-guardrail",
        request_data={},
        guardrail_name="bedrock-block",
    )
    bedrock_action, bedrock_patterns = ProxyLogging._extract_guardrail_action_and_patterns(
        guardrail_name="bedrock-block",
        new_entries=(bedrock_entry,),
        status="error",
        exc=bedrock_exc,
    )
    assert bedrock_action == "blocked"
    assert bedrock_patterns == ("financial-advice", "HATE")


@pytest.mark.asyncio
async def test_guardrail_action_metric_emits_for_logging_only_and_post_mcp_tool_call_hooks(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from litellm.litellm_core_utils.litellm_logging import Logging, _LogHookRun, _McpToolCallRun
    from litellm.types.mcp import MCPPostCallResponseObject

    prom_logger = _fresh_prometheus_logger()

    class LoggingOnlyMaskGuardrail(CustomGuardrail):
        async def async_logging_hook(self, kwargs, result, call_type):
            updated = dict(kwargs)
            updated["messages"] = [{"role": "user", "content": "[REDACTED]"}]
            return updated, result

    class PostMcpHookGuardrail(CustomGuardrail):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            return MCPPostCallResponseObject(
                mcp_tool_call_response=[SimpleNamespace(type="text", text="[MASKED]")],
                hidden_params=response_obj.hidden_params,
            )

    logging_cb = LoggingOnlyMaskGuardrail(
        guardrail_name="log-only-gr",
        event_hook=GuardrailEventHooks.logging_only,
        default_on=True,
    )
    mcp_cb = PostMcpHookGuardrail(
        guardrail_name="mcp-tool-hook-gr",
        event_hook=GuardrailEventHooks.post_mcp_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, logging_cb, mcp_cb])

    logging_obj = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "secret"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-logging-only",
        function_id="fn-1",
    )
    logging_obj.model_call_details = {
        "messages": [{"role": "user", "content": "secret"}],
        "litellm_params": {"metadata": {"user_api_key_team_alias": "log-team"}},
    }
    await logging_obj._async_logging_hook(
        prepared=_LogHookRun(details=logging_obj.model_call_details, result=None),
        callback=logging_cb,
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="log-only-gr",
            action="masked",
            team_alias="log-team",
            hook_type="logging_only",
        )
        == 1.0
    )

    mcp_run = _McpToolCallRun(
        kwargs={"litellm_params": {"metadata": {"user_api_key_team_alias": "mcp-hook-team"}}},
        response_obj=SimpleNamespace(content=[SimpleNamespace(type="text", text="raw-secret")]),
        structured_result=SimpleNamespace(structured_content=None, is_error=False),
        start_time=datetime.now(timezone.utc),
        end_time=datetime.now(timezone.utc),
        hidden_params={},
    )
    await logging_obj._post_mcp_tool_call_one(mcp_run, mcp_cb)

    assert (
        _guardrail_action_sample(
            guardrail_name="mcp-tool-hook-gr",
            action="masked",
            team_alias="mcp-hook-team",
            hook_type="post_mcp_call",
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_guardrail_action_metric_emits_for_per_chunk_streaming_hook_block(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    prom_logger = _fresh_prometheus_logger()

    class ChunkBlockingGuardrail(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict, response):
            raise HTTPException(status_code=400, detail={"error": "Violated guardrail policy"})

    cb = ChunkBlockingGuardrail(
        guardrail_name="chunk-block-gr",
        event_hook=GuardrailEventHooks.post_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, cb])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    chunk = litellm.ModelResponseStream(choices=[{"delta": {"content": "forbidden"}, "index": 0}])
    with pytest.raises(HTTPException):
        await proxy_logging.async_post_call_streaming_hook(
            user_api_key_dict=make_user_api_key_auth(team_alias="chunk-team"),
            response=chunk,
            data={"metadata": {}},
        )

    assert (
        _guardrail_action_sample(
            guardrail_name="chunk-block-gr",
            action="blocked",
            team_alias="chunk-team",
            hook_type="post_call",
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_logging_only_guardrail_still_redacts_when_proxy_utils_cannot_be_imported(monkeypatch):
    import sys

    from litellm.litellm_core_utils.litellm_logging import Logging, _LogHookRun

    class RedactingLoggingGuardrail(CustomGuardrail):
        async def async_logging_hook(self, kwargs, result, call_type):
            kwargs["messages"] = [{"role": "user", "content": "[REDACTED]"}]
            return kwargs, result

    guardrail = RedactingLoggingGuardrail(
        guardrail_name="sdk-logging-redactor",
        event_hook=GuardrailEventHooks.logging_only,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setitem(sys.modules, "litellm.proxy.utils", None)

    logging_obj = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "my secret ssn"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="sdk-redact-1",
        function_id="fn-1",
    )
    logging_obj.model_call_details = {
        "messages": [{"role": "user", "content": "my secret ssn"}],
        "litellm_params": {"metadata": {}},
    }

    await logging_obj._async_logging_hook(
        prepared=_LogHookRun(details=logging_obj.model_call_details, result="ok"),
        callback=guardrail,
    )

    assert logging_obj.model_call_details["messages"] == [{"role": "user", "content": "[REDACTED]"}]


@pytest.mark.asyncio
async def test_logging_only_guardrail_verdicts_in_standard_logging_object_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging, _LogHookRun

    prom_logger: Final = _fresh_prometheus_logger()

    class LoggingOnlyScanGuardrail(CustomGuardrail):
        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger.async_logging_hook contract
            result: object,
            call_type: object,
        ) -> tuple[dict[str, object], object]:
            raw_slo: Final = kwargs["standard_logging_object"]
            assert isinstance(raw_slo, dict)
            slo: Final[dict[str, object]] = dict(raw_slo)  # mutable-ok: builds updated standard_logging_object copy
            raw_existing: Final = slo.get("guardrail_information")
            existing: Final[list[object]] = (  # mutable-ok: appends synthetic guardrail verdict entry
                list(raw_existing) if isinstance(raw_existing, list) else []
            )
            existing.append(
                {
                    "guardrail_name": self.guardrail_name,
                    "guardrail_status": "success",
                    "masked_entity_count": {"company_token": 1},
                }
            )
            slo["guardrail_information"] = existing
            return {**kwargs, "standard_logging_object": slo}, result

    guardrail: Final = LoggingOnlyScanGuardrail(
        guardrail_name="log-only-scanner",
        event_hook=GuardrailEventHooks.logging_only,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, guardrail])

    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "unchanged"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="log-only-slo-1",
        function_id="fn-1",
    )
    logging_obj.model_call_details = {
        "messages": [{"role": "user", "content": "unchanged"}],
        "litellm_params": {"metadata": {"user_api_key_team_alias": "platform-eng"}},
        "standard_logging_object": {
            "guardrail_information": [
                {
                    "guardrail_name": "earlier-pre-call",
                    "guardrail_status": "guardrail_intervened",
                }
            ]
        },
    }

    await logging_obj._async_logging_hook(
        prepared=_LogHookRun(details=logging_obj.model_call_details, result="ok"),
        callback=guardrail,
    )

    assert (
        _guardrail_action_sample(
            guardrail_name="log-only-scanner",
            action="masked",
            team_alias="platform-eng",
            hook_type="logging_only",
        )
        == 1.0
    )
    assert (
        _guardrail_action_sample(
            guardrail_name="log-only-scanner",
            action="passed",
            team_alias="platform-eng",
            hook_type="logging_only",
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "action"), [("pre_mcp_call", "blocked"), ("during_mcp_call", "masked")])
async def test_cisco_mcp_output_counts_the_recorded_verdict(
    monkeypatch: pytest.MonkeyPatch, mode: str, action: str
) -> None:
    from datetime import datetime, timezone

    from mcp.types import CallToolResult, TextContent

    from tests.unit.proxy.guardrails.guardrail_hooks._cisco_ai_defense_test_utils import (
        _make_guardrail,
        _patch_inspection_post,
        _redact_response,
        _violation_response,
    )

    guardrail: Final = _make_guardrail(name="cisco-example", event_hook=mode)
    monkeypatch.setattr(litellm, "callbacks", [_fresh_prometheus_logger(), guardrail])
    monkeypatch.setattr(litellm, "success_callback", [guardrail])
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logger: Final = LiteLLMLoggingObj(
        model="example",
        messages=[],
        stream=False,
        call_type="call_mcp_tool",
        start_time=now,
        litellm_call_id="example",
        function_id="example",
    )
    result: Final = CallToolResult(content=[TextContent(type="text", text="original")])
    verdict: Final = _violation_response() if action == "blocked" else _redact_response(sanitized_text="replacement")
    with _patch_inspection_post(guardrail, AsyncMock(return_value=verdict)):
        returned: Final = await logger.async_post_mcp_tool_call_hook(
            {"name": "example", "original_response": result}, result, now, now
        )

    text_block: Final = returned.content[0]
    assert isinstance(text_block, TextContent)
    if action == "blocked":
        assert returned.is_error
        assert json.loads(text_block.text)["action"] == "block"
    else:
        assert text_block.text == "replacement"
    assert (
        _guardrail_action_sample(
            guardrail_name="cisco-example", action=action, team_alias="", hook_type="post_mcp_call"
        )
        == 1.0
    )


@pytest.mark.asyncio
async def test_post_mcp_tool_call_skips_metrics_for_idle_unmatched_and_cancelled_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from dataclasses import dataclass
    from datetime import datetime, timezone

    from mcp.types import CallToolResult, TextContent

    from litellm.litellm_core_utils.litellm_logging import Logging, _McpToolCallRun
    from litellm.types.llms.base import HiddenParams

    @dataclass
    class _StructuredResult:
        structured_content: object = None
        is_error: bool = False

    prom_logger: Final = _fresh_prometheus_logger()

    class IdleGuardrail(CustomGuardrail):
        pass

    class UnmatchedMcpHookGuardrail(CustomGuardrail):
        async def async_post_mcp_tool_call_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger.async_post_mcp_tool_call_hook contract
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            return None

    class CancelledMcpHookGuardrail(CustomGuardrail):
        async def async_post_mcp_tool_call_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger.async_post_mcp_tool_call_hook contract
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            raise asyncio.CancelledError

    idle_cb: Final = IdleGuardrail(
        guardrail_name="idle-pre-call-gr",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    unmatched_cb: Final = UnmatchedMcpHookGuardrail(
        guardrail_name="unmatched-mcp-gr",
        event_hook=GuardrailEventHooks.post_mcp_call,
        default_on=False,
    )
    pre_mcp_only_cb: Final = UnmatchedMcpHookGuardrail(
        guardrail_name="pre-mcp-only-gr",
        event_hook=GuardrailEventHooks.pre_mcp_call,
        default_on=True,
    )
    cancelled_cb: Final = CancelledMcpHookGuardrail(
        guardrail_name="cancelled-mcp-gr",
        event_hook=GuardrailEventHooks.post_mcp_call,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [prom_logger, idle_cb, unmatched_cb, pre_mcp_only_cb, cancelled_cb])

    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=now,
        litellm_call_id="mcp-skip-1",
        function_id="fn-1",
    )

    def _mcp_run() -> _McpToolCallRun:
        response_obj: Final = CallToolResult(content=[TextContent(type="text", text="raw")], isError=False)
        return _McpToolCallRun(
            kwargs={"metadata": {"user_api_key_team_alias": "platform-eng"}},
            response_obj=response_obj,
            structured_result=_StructuredResult(),
            start_time=now,
            end_time=now,
            hidden_params=HiddenParams(),
        )

    await logging_obj._post_mcp_tool_call_one(_mcp_run(), idle_cb)
    await logging_obj._post_mcp_tool_call_one(_mcp_run(), unmatched_cb)
    await logging_obj._post_mcp_tool_call_one(_mcp_run(), pre_mcp_only_cb)
    with pytest.raises(asyncio.CancelledError):
        await logging_obj._post_mcp_tool_call_one(_mcp_run(), cancelled_cb)

    for name in ("idle-pre-call-gr", "unmatched-mcp-gr", "pre-mcp-only-gr", "cancelled-mcp-gr"):
        assert (
            _guardrail_action_sample(
                guardrail_name=name,
                action="passed",
                team_alias="platform-eng",
                hook_type="post_mcp_call",
            )
            is None
        )


def test_inputs_were_modified_ignores_omitted_keys_on_passthrough():
    class _PassthroughGuardrail(CustomGuardrail):
        pass

    guardrail = _PassthroughGuardrail(guardrail_name="generic-passthrough", default_on=True)
    original_inputs = {
        "texts": ["hello world"],
        "structured_messages": [{"role": "user", "content": "hello world"}],
        "model": "gpt-4o",
    }

    assert guardrail._inputs_were_modified(original_inputs, {"texts": ["hello world"]}) is False
    assert guardrail._inputs_were_modified(original_inputs, {"texts": ["[REDACTED]"]}) is True
