"""
Tests for the pipeline executor.

Uses mock guardrails to validate pipeline execution without external services.
"""

import copy
import json
import logging
import pickle
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import chain
from typing import Final, Literal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from prometheus_client import REGISTRY

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import (
    CustomCodeGuardrail,
)
from litellm.proxy.policy_engine import policy_endpoints
from litellm.proxy.policy_engine.pipeline_executor import (
    PipelineExecutor,
    UndeliverableStreamRewrite,
    pipeline_step_is_detect_only,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.policy_engine import PipelineTestRequest
from litellm.types.proxy.policy_engine.pipeline_types import (
    GuardrailPipeline,
    PipelineStep,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs

try:
    from fastapi.exceptions import HTTPException
except ImportError:
    HTTPException = None


# ─────────────────────────────────────────────────────────────────────────────
# Mock Guardrails
# ─────────────────────────────────────────────────────────────────────────────


class AlwaysFailGuardrail(CustomGuardrail):
    """Mock guardrail that always raises HTTPException(400)."""

    def __init__(self, guardrail_name: str):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.calls = 0

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        raise HTTPException(status_code=400, detail="Content policy violation")


class UnappliableRewriteGuardrail(CustomGuardrail):
    """Raises the error an endpoint translation raises for a rewrite it cannot apply."""

    def __init__(self, guardrail_name: str):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.calls = 0

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        raise UnappliableRequestRewrite(self.guardrail_name)


class HttpStatusGuardrail(CustomGuardrail):
    """Raises HTTPException with a configurable status (e.g. 503 for API outage)."""

    def __init__(self, guardrail_name: str, status_code: int):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.status_code = status_code
        self.calls = 0

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        raise HTTPException(status_code=self.status_code, detail="Simulated HTTP error")


class AlwaysPassGuardrail(CustomGuardrail):
    """Mock guardrail that always passes."""

    def __init__(self, guardrail_name: str):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.calls = 0

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1


class StreamScopedPassGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str, stream_scope: object):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
            stream_scope=stream_scope,
        )
        self.calls = 0

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1


class PassthroughBlockGuardrail(CustomGuardrail):
    """Mock guardrail that blocks using the legacy passthrough contract."""

    def __init__(self, guardrail_name: str):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.calls = 0

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        self.raise_passthrough_exception(
            violation_message="Content policy violation",
            request_data=data,
            detection_info={"source": "passthrough"},
        )


class PiiMaskingGuardrail(CustomGuardrail):
    """Mock guardrail that masks PII in messages and returns modified data."""

    def __init__(self, guardrail_name: str):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.calls = 0
        self.received_messages = None

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        self.received_messages = data.get("messages", [])
        masked_messages = []
        for msg in data.get("messages", []):
            masked_msg = dict(msg)
            masked_msg["content"] = msg["content"].replace("John Smith", "[REDACTED]")
            masked_messages.append(masked_msg)
        return {"messages": masked_messages}


class ContentCheckGuardrail(CustomGuardrail):
    """Mock guardrail that records what messages it received."""

    def __init__(self, guardrail_name: str):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
        )
        self.calls = 0
        self.received_messages = None

    def should_run_guardrail(self, data, event_type) -> bool:
        return True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        self.received_messages = data.get("messages", [])


class RecordingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str, scan_raw_request: bool = False, block: bool = True):
        super().__init__(
            guardrail_name=guardrail_name,
            event_hook="pre_call",
            default_on=True,
            scan_raw_request=scan_raw_request,
        )
        self.block = block

    def should_run_guardrail(self, data: dict[str, object], event_type: GuardrailEventHooks) -> bool:
        return True

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> dict[str, object]:
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"detected": ["aws_access_key"]},
            request_data=data,
            guardrail_status="guardrail_intervened" if self.block else "success",
        )
        if self.block:
            raise HTTPException(status_code=400, detail="Content policy violation")
        return copy.deepcopy(data)


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
@pytest.mark.parametrize("scan_raw_request", [False, True])
@pytest.mark.parametrize("on_fail", ["block", "modify_response"])
async def test_terminal_block_carries_guardrail_information_to_request(
    monkeypatch: pytest.MonkeyPatch, scan_raw_request: bool, on_fail: Literal["block", "modify_response"]
):
    """
    Spend logging and the Guardrails Monitor read standard_logging_guardrail_information
    off the caller's request dict. A blocking step records it on the executor's
    working copy (or the raw-request snapshot), so the terminal result must carry it
    back onto the request or the block is never counted.
    """
    guard = RecordingGuardrail(guardrail_name="credentials-api-keys", scan_raw_request=scan_raw_request)
    monkeypatch.setattr(litellm, "callbacks", [guard])
    data = {
        "messages": [{"role": "user", "content": "key AKIAIOSFODNN7EXAMPLE"}],
        "metadata": {"user_api_key_hash": "abc"},
    }

    result = await PipelineExecutor.execute_steps(
        steps=[PipelineStep(guardrail="credentials-api-keys", on_fail=on_fail, on_pass="next")],
        mode="pre_call",
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="baseline-pii-protection",
        raw_request_snapshot={"messages": data["messages"], "metadata": {"user_api_key_hash": "abc"}},
    )

    assert result.terminal_action == on_fail
    recorded = data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_name"] for entry in recorded] == ["credentials-api-keys"]
    assert recorded[0]["guardrail_status"] == "guardrail_intervened"
    assert data["metadata"]["user_api_key_hash"] == "abc"
    assert "guardrails" not in data["metadata"]


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_terminal_block_merges_guardrail_information_without_duplicates(monkeypatch: pytest.MonkeyPatch):
    """A pass_data step that returns a rewritten copy of the request, and a scan_raw_request step
    that evaluates a deep copy taken before the pipeline ran, both leave earlier entries in two
    dicts at once. Those must be carried back once while every step's own entry is kept."""
    first = RecordingGuardrail(guardrail_name="pii-scan", block=False)
    second = RecordingGuardrail(guardrail_name="credentials-api-keys", scan_raw_request=True)
    monkeypatch.setattr(litellm, "callbacks", [first, second])
    earlier = {"guardrail_name": "earlier-guard", "guardrail_status": "success"}
    data = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}
    data["metadata"]["standard_logging_guardrail_information"] = [earlier]

    result = await PipelineExecutor.execute_steps(
        steps=[
            PipelineStep(guardrail="pii-scan", on_fail="block", on_pass="next", pass_data=True),
            PipelineStep(guardrail="credentials-api-keys", on_fail="block", on_pass="next"),
        ],
        mode="pre_call",
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="baseline-pii-protection",
        raw_request_snapshot={
            "messages": data["messages"],
            "metadata": {"standard_logging_guardrail_information": [dict(earlier)]},
        },
    )

    assert result.terminal_action == "block"
    recorded = data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_name"] for entry in recorded] == ["earlier-guard", "pii-scan", "credentials-api-keys"]


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_repeated_scan_raw_request_step_is_counted_once_per_evaluation(monkeypatch: pytest.MonkeyPatch):
    """Running the same raw-scan guardrail twice yields two identical entries; both must reach the caller,
    while the entries the raw snapshot already held before the pipeline ran are not copied again."""
    guard = RecordingGuardrail(guardrail_name="credentials-raw", scan_raw_request=True, block=False)
    monkeypatch.setattr(litellm, "callbacks", [guard])
    earlier = {"guardrail_name": "earlier-guard", "guardrail_status": "success"}
    data = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}
    data["metadata"]["standard_logging_guardrail_information"] = [earlier]

    result = await PipelineExecutor.execute_steps(
        steps=[
            PipelineStep(guardrail="credentials-raw", on_fail="block", on_pass="next"),
            PipelineStep(guardrail="credentials-raw", on_fail="block", on_pass="next"),
        ],
        mode="pre_call",
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="raw-scan-policy",
        raw_request_snapshot={
            "messages": data["messages"],
            "metadata": {"standard_logging_guardrail_information": [dict(earlier)]},
        },
    )

    assert result.terminal_action == "allow"
    assert result.modified_data is not None
    recorded = result.modified_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_name"] for entry in recorded] == ["earlier-guard", "credentials-raw", "credentials-raw"]


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_escalation_step1_fails_step2_blocks(monkeypatch):
    """
    Pipeline: simple-filter (on_fail: next) -> advanced-filter (on_fail: block)
    Input: request that fails simple-filter
    Expected: simple-filter fails -> escalate -> advanced-filter fails -> block
    """
    simple_guard = AlwaysFailGuardrail(guardrail_name="simple-filter")
    advanced_guard = AlwaysFailGuardrail(guardrail_name="advanced-filter")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(guardrail="simple-filter", on_fail="next", on_pass="allow"),
            PipelineStep(guardrail="advanced-filter", on_fail="block", on_pass="allow"),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [simple_guard, advanced_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "bad content"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert simple_guard.calls == 1
    assert advanced_guard.calls == 1
    assert result.terminal_action == "block"
    assert len(result.step_results) == 2
    assert result.step_results[0].guardrail_name == "simple-filter"
    assert result.step_results[0].outcome == "fail"
    assert result.step_results[0].action_taken == "next"
    assert result.step_results[1].guardrail_name == "advanced-filter"
    assert result.step_results[1].outcome == "fail"
    assert result.step_results[1].action_taken == "block"


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_block_carries_original_guardrail_exception(monkeypatch):
    """A blocking step must expose the guardrail's own raised exception on the
    result so the caller can re-raise it verbatim, giving the policy path the
    same response/trace as a direct guardrail attachment."""
    guard = AlwaysFailGuardrail(guardrail_name="moderation-filter")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="moderation-filter", on_fail="block", on_pass="allow")],
    )

    monkeypatch.setattr(litellm, "callbacks", [guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "bad content"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert result.terminal_action == "block"
    assert isinstance(result.original_exception, HTTPException)
    assert result.original_exception.status_code == 400
    assert result.original_exception.detail == "Content policy violation"


@pytest.mark.asyncio
async def test_pipeline_step_honors_stream_scope(monkeypatch):
    stream_only = StreamScopedPassGuardrail(guardrail_name="stream-only", stream_scope="streaming")
    later = AlwaysFailGuardrail(guardrail_name="later-block")
    monkeypatch.setattr(litellm, "callbacks", [stream_only, later])
    steps = [
        PipelineStep(guardrail="stream-only", on_fail="block", on_pass="allow"),
        PipelineStep(guardrail="later-block", on_fail="block", on_pass="allow"),
    ]

    skipped = await PipelineExecutor.execute_steps(
        steps=steps,
        mode="pre_call",
        data={"messages": [{"role": "user", "content": "hi"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="stream-scope",
    )
    assert stream_only.calls == 0
    assert later.calls == 1
    assert skipped.step_results[0].outcome == "skip"
    assert skipped.step_results[0].action_taken == "next"
    assert skipped.terminal_action == "block"

    stream_only.calls = 0
    later.calls = 0
    ran = await PipelineExecutor.execute_steps(
        steps=steps,
        mode="pre_call",
        data={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="stream-scope",
    )
    assert stream_only.calls == 1
    assert later.calls == 0
    assert ran.step_results[0].outcome == "pass"
    assert ran.terminal_action == "allow"


@pytest.mark.asyncio
async def test_unsupported_mode_yields_error_outcome_without_exception(monkeypatch):
    """An unexpected hook mode must surface as an error outcome (carrying no
    original exception), not crash or run the guardrail."""
    guard = AlwaysPassGuardrail(guardrail_name="filter")

    monkeypatch.setattr(litellm, "callbacks", [guard])

    result = await PipelineExecutor.execute_steps(
        steps=[PipelineStep(guardrail="filter", on_error="block", on_fail="block")],
        mode="during_call",
        data={"messages": [{"role": "user", "content": "hi"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert guard.calls == 0
    assert result.terminal_action == "block"
    assert result.step_results[0].outcome == "error"
    assert "Unsupported pipeline mode: during_call" in result.step_results[0].error_detail
    assert result.original_exception is None


@pytest.mark.asyncio
async def test_passthrough_guardrail_failure_can_pipeline_block(monkeypatch):
    """
    Pipeline: passthrough guardrail (on_fail: block)
    Expected: passthrough ModifyResponseException is treated as policy fail,
    and the pipeline terminal action is block.
    """
    passthrough_guard = PassthroughBlockGuardrail(guardrail_name="passthrough-filter")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="passthrough-filter",
                on_fail="block",
                on_pass="allow",
            ),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [passthrough_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "bad content"}],
        },
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert passthrough_guard.calls == 1
    assert result.terminal_action == "block"
    assert len(result.step_results) == 1
    assert result.step_results[0].guardrail_name == "passthrough-filter"
    assert result.step_results[0].outcome == "fail"
    assert result.step_results[0].action_taken == "block"
    assert result.error_message == "Content policy violation"


@pytest.mark.asyncio
async def test_custom_code_guardrail_failure_can_pipeline_block(monkeypatch):
    """
    Pipeline: custom code guardrail (on_fail: block)
    Expected: custom code keeps its standalone passthrough block behavior, and
    the pipeline converts that guardrail intervention into a block action.
    """
    custom_guard = CustomCodeGuardrail(
        guardrail_name="custom-code-filter",
        custom_code=('def apply_guardrail(inputs, request_data, input_type):\n    return block("SSN detected")\n'),
    )

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="custom-code-filter",
                on_fail="block",
                on_pass="allow",
            ),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [custom_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "123-45-6789"}],
        },
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert result.terminal_action == "block"
    assert len(result.step_results) == 1
    assert result.step_results[0].guardrail_name == "custom-code-filter"
    assert result.step_results[0].outcome == "fail"
    assert result.step_results[0].action_taken == "block"
    assert result.error_message == "SSN detected"


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_early_allow_step1_passes_step2_skipped(monkeypatch):
    """
    Pipeline: simple-filter (on_pass: allow) -> advanced-filter
    Input: clean request that passes simple-filter
    Expected: simple-filter passes -> allow (advanced-filter never called)
    """
    simple_guard = AlwaysPassGuardrail(guardrail_name="simple-filter")
    advanced_guard = AlwaysFailGuardrail(guardrail_name="advanced-filter")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(guardrail="simple-filter", on_fail="next", on_pass="allow"),
            PipelineStep(guardrail="advanced-filter", on_fail="block", on_pass="allow"),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [simple_guard, advanced_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "clean content"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert simple_guard.calls == 1
    assert advanced_guard.calls == 0
    assert result.terminal_action == "allow"
    assert len(result.step_results) == 1
    assert result.step_results[0].outcome == "pass"
    assert result.step_results[0].action_taken == "allow"


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_escalation_step1_fails_step2_passes(monkeypatch):
    """
    Pipeline: simple-filter (on_fail: next) -> advanced-filter (on_pass: allow)
    Input: request that fails simple but passes advanced
    Expected: simple-filter fails -> escalate -> advanced-filter passes -> allow
    """
    simple_guard = AlwaysFailGuardrail(guardrail_name="simple-filter")
    advanced_guard = AlwaysPassGuardrail(guardrail_name="advanced-filter")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(guardrail="simple-filter", on_fail="next", on_pass="allow"),
            PipelineStep(guardrail="advanced-filter", on_fail="block", on_pass="allow"),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [simple_guard, advanced_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "borderline content"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert simple_guard.calls == 1
    assert advanced_guard.calls == 1
    assert result.terminal_action == "allow"
    assert len(result.step_results) == 2
    assert result.step_results[0].outcome == "fail"
    assert result.step_results[0].action_taken == "next"
    assert result.step_results[1].outcome == "pass"
    assert result.step_results[1].action_taken == "allow"


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_data_forwarding_pii_masking(monkeypatch):
    """
    Pipeline: pii-masker (pass_data: true, on_pass: next) -> content-check (on_pass: allow)
    Input: "Hello John Smith"
    Expected: pii-masker masks -> content-check receives "[REDACTED]" -> allow
    """
    pii_guard = PiiMaskingGuardrail(guardrail_name="pii-masker")
    content_guard = ContentCheckGuardrail(guardrail_name="content-check")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="pii-masker",
                on_fail="block",
                on_pass="next",
                pass_data=True,
            ),
            PipelineStep(guardrail="content-check", on_fail="block", on_pass="allow"),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [pii_guard, content_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "Hello John Smith"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="pii-then-safety",
    )

    assert pii_guard.calls == 1
    assert content_guard.calls == 1
    assert content_guard.received_messages[0]["content"] == "Hello [REDACTED]"
    assert result.terminal_action == "allow"
    assert result.modified_data is not None
    assert result.modified_data["messages"][0]["content"] == "Hello [REDACTED]"


@pytest.mark.asyncio
async def test_scan_raw_request_step_sees_pre_pipeline_content(monkeypatch):
    """
    veria-ai finding on BerriAI/litellm#34940: a scan_raw_request=True guardrail
    that is itself a pipeline step never saw raw_request_snapshot at all --
    execute_steps had no way to receive it, so it evaluated whatever an earlier
    pass_data step in the same pipeline had already rewritten, defeating the
    whole point of the flag for pipeline-managed guardrails.

    Pipeline: pii-masker (pass_data: true, on_pass: next) -> content-check
    (scan_raw_request=True, on_pass: allow). Input: "Hello John Smith".
    content-check must still see the original, unmasked content.
    """
    pii_guard = PiiMaskingGuardrail(guardrail_name="pii-masker")
    content_guard = ContentCheckGuardrail(guardrail_name="content-check")
    content_guard.scan_raw_request = True

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="pii-masker",
                on_fail="block",
                on_pass="next",
                pass_data=True,
            ),
            PipelineStep(guardrail="content-check", on_fail="block", on_pass="allow"),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [pii_guard, content_guard])
    original_data = {"messages": [{"role": "user", "content": "Hello John Smith"}]}

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data=original_data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="pii-then-safety",
        raw_request_snapshot=original_data,
    )

    assert pii_guard.calls == 1
    assert content_guard.calls == 1
    assert content_guard.received_messages[0]["content"] == "Hello John Smith"
    assert result.terminal_action == "allow"


@pytest.mark.asyncio
async def test_guardrail_not_found_uses_on_fail(monkeypatch):
    """
    If a guardrail is not found, treat as error and use on_fail action.
    """
    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="nonexistent-guard",
                on_fail="block",
                on_pass="allow",
            ),
        ],
    )

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "test"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test-policy",
    )

    assert result.terminal_action == "block"
    assert result.step_results[0].outcome == "error"
    assert "not found" in result.step_results[0].error_detail


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_on_error_next_fallback_on_api_outage_on_fail_blocks_content(monkeypatch):
    """
    Policy intervention (400) uses on_fail; technical error (503) uses on_error.

    Primary returns 503 -> on_error: next -> fallback runs -> allow.
    """
    primary = HttpStatusGuardrail("primary-mod", status_code=503)
    fallback = AlwaysPassGuardrail("fallback-filter")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="primary-mod",
                on_fail="block",
                on_error="next",
                on_pass="allow",
            ),
            PipelineStep(
                guardrail="fallback-filter",
                on_fail="block",
                on_pass="allow",
            ),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [primary, fallback])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "any"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="mod-fallback",
    )

    assert primary.calls == 1
    assert fallback.calls == 1
    assert result.terminal_action == "allow"
    assert result.step_results[0].outcome == "error"
    assert result.step_results[0].action_taken == "next"
    assert result.step_results[1].outcome == "pass"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "on_fail, on_error",
    [("block", "allow"), ("next", "block"), ("allow", "block"), ("allow", "allow"), ("next", "next"), ("next", None)],
)
async def test_unappliable_rewrite_blocks_whatever_on_fail_and_on_error_say(monkeypatch, on_fail, on_error):
    """
    A rewrite the endpoint cannot apply blocks the pipeline, so no on_fail or on_error action sends the original request on.
    """
    rewriter = UnappliableRewriteGuardrail("rewriter")
    later = AlwaysPassGuardrail("later-step")
    monkeypatch.setattr(litellm, "callbacks", [rewriter, later])

    result = await PipelineExecutor.execute_steps(
        steps=[
            PipelineStep(guardrail="rewriter", on_pass="next", on_fail=on_fail, on_error=on_error),
            PipelineStep(guardrail="later-step", on_pass="allow", on_fail="block"),
        ],
        mode="pre_call",
        data={"messages": [{"role": "user", "content": "card 4111 1111 1111 1111"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="rewrite-policy",
    )

    assert rewriter.calls == 1
    assert later.calls == 0
    assert result.terminal_action == "block"
    assert result.step_results[0].action_taken == "block"
    assert isinstance(result.original_exception, UnappliableRequestRewrite)


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_on_fail_next_on_content_on_error_block_stops_api_fallback(monkeypatch):
    """
    Content policy fail (400) uses on_fail: next; API error uses on_error: block (no second step).
    """
    primary_content = AlwaysFailGuardrail("strict-mod")
    primary_api = HttpStatusGuardrail("strict-mod", status_code=503)
    fallback = AlwaysPassGuardrail("fallback-filter")

    # Content violation: on_fail next -> would reach fallback if we had two steps
    pipeline_content = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="strict-mod",
                on_fail="next",
                on_error="block",
                on_pass="allow",
            ),
            PipelineStep(
                guardrail="fallback-filter",
                on_fail="block",
                on_pass="allow",
            ),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [primary_content, fallback])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline_content.steps,
        mode=pipeline_content.mode,
        data={"messages": [{"role": "user", "content": "bad"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test",
    )
    assert result.terminal_action == "allow"
    assert primary_content.calls == 1
    assert fallback.calls == 1

    # API outage: on_error block -> do not run fallback
    fallback.calls = 0
    monkeypatch.setattr(litellm, "callbacks", [primary_api, fallback])
    result = await PipelineExecutor.execute_steps(
        steps=pipeline_content.steps,
        mode=pipeline_content.mode,
        data={"messages": [{"role": "user", "content": "ok"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test",
    )
    assert result.terminal_action == "block"
    assert primary_api.calls == 1
    assert fallback.calls == 0
    assert result.step_results[0].outcome == "error"
    assert result.step_results[0].action_taken == "block"


@pytest.mark.asyncio
async def test_guardrail_not_found_with_next_continues(monkeypatch):
    """
    If a guardrail is not found and on_fail is 'next', continue to next step.
    """
    pass_guard = AlwaysPassGuardrail(guardrail_name="fallback-guard")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(
                guardrail="nonexistent-guard",
                on_fail="next",
                on_pass="allow",
            ),
            PipelineStep(
                guardrail="fallback-guard",
                on_fail="block",
                on_pass="allow",
            ),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [pass_guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "test"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test-policy",
    )

    assert result.terminal_action == "allow"
    assert len(result.step_results) == 2
    assert result.step_results[0].outcome == "error"
    assert result.step_results[0].action_taken == "next"
    assert result.step_results[1].outcome == "pass"
    assert pass_guard.calls == 1


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_single_step_pipeline_block(monkeypatch):
    """Single step pipeline that blocks."""
    guard = AlwaysFailGuardrail(guardrail_name="blocker")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="blocker", on_fail="block")],
    )

    monkeypatch.setattr(litellm, "callbacks", [guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "test"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test",
    )

    assert result.terminal_action == "block"
    assert guard.calls == 1


@pytest.mark.asyncio
async def test_single_step_pipeline_allow(monkeypatch):
    """Single step pipeline that allows."""
    guard = AlwaysPassGuardrail(guardrail_name="passer")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="passer", on_pass="allow")],
    )

    monkeypatch.setattr(litellm, "callbacks", [guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "test"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test",
    )

    assert result.terminal_action == "allow"
    assert guard.calls == 1


@pytest.mark.asyncio
async def test_allow_restores_independent_guardrails_list(monkeypatch):
    """
    Request activates an independent guardrail; an unrelated pipeline runs and allows.
    Expected: no modified_data escapes, so the request's guardrails list survives
    and the independent guardrail still runs at later lifecycle stages (post_call).
    Regression: LIT-6587 (pipeline clobbered the list with its last step's guardrail).
    """
    pipeline_guard = AlwaysPassGuardrail(guardrail_name="input-scan")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="input-scan", on_fail="block", on_pass="allow")],
    )

    monkeypatch.setattr(litellm, "callbacks", [pipeline_guard])

    data = {
        "messages": [{"role": "user", "content": "clean content"}],
        "metadata": {"guardrails": ["independent-output-guard"]},
    }
    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="input-pipeline-policy",
    )

    assert pipeline_guard.calls == 1
    assert result.terminal_action == "allow"
    propagated = result.modified_data or data
    assert propagated["metadata"]["guardrails"] == ["independent-output-guard"]
    assert data["metadata"]["guardrails"] == ["independent-output-guard"]


@pytest.mark.asyncio
async def test_allow_does_not_leak_guardrails_into_bare_request(monkeypatch):
    """A request without metadata must not gain a metadata.guardrails list from the pipeline."""
    pipeline_guard = AlwaysPassGuardrail(guardrail_name="input-scan")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="input-scan", on_fail="block", on_pass="allow")],
    )

    monkeypatch.setattr(litellm, "callbacks", [pipeline_guard])

    data = {"messages": [{"role": "user", "content": "clean content"}]}
    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="input-pipeline-policy",
    )

    assert result.terminal_action == "allow"
    propagated = result.modified_data or data
    assert "guardrails" not in propagated.get("metadata", {})
    assert "metadata" not in data


@pytest.mark.asyncio
async def test_data_forwarding_keeps_changes_and_restores_guardrails_list(monkeypatch):
    """A pass_data pipeline's modifications propagate while the request's guardrails list is restored."""
    pii_guard = PiiMaskingGuardrail(guardrail_name="pii-masker")
    content_guard = ContentCheckGuardrail(guardrail_name="content-check")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[
            PipelineStep(guardrail="pii-masker", on_fail="block", on_pass="next", pass_data=True),
            PipelineStep(guardrail="content-check", on_fail="block", on_pass="allow"),
        ],
    )

    monkeypatch.setattr(litellm, "callbacks", [pii_guard, content_guard])

    data = {
        "messages": [{"role": "user", "content": "Hello John Smith"}],
        "metadata": {"guardrails": ["independent-output-guard"]},
    }
    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="pii-then-safety",
    )

    assert result.terminal_action == "allow"
    assert result.modified_data is not None
    assert result.modified_data["messages"][0]["content"] == "Hello [REDACTED]"
    assert result.modified_data["metadata"]["guardrails"] == ["independent-output-guard"]


@pytest.mark.asyncio
async def test_step_results_include_duration(monkeypatch):
    """Step results should include timing information."""
    guard = AlwaysPassGuardrail(guardrail_name="timed")

    pipeline = GuardrailPipeline(
        mode="pre_call",
        steps=[PipelineStep(guardrail="timed")],
    )

    monkeypatch.setattr(litellm, "callbacks", [guard])

    result = await PipelineExecutor.execute_steps(
        steps=pipeline.steps,
        mode=pipeline.mode,
        data={"messages": [{"role": "user", "content": "test"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="test",
    )

    assert result.step_results[0].duration_seconds is not None
    assert result.step_results[0].duration_seconds >= 0


class _PolicyOptOutGuardrail(CustomGuardrail):
    """Implements apply_guardrail for the direct endpoint but keeps its native hooks.

    apply_guardrail is defined here rather than inherited because the dispatch check
    reads the leaf class __dict__.
    """

    use_native_lifecycle_hooks = True

    def __init__(self):
        super().__init__(guardrail_name="policy-opt-out", default_on=True)
        self.native_pre_call_ran = False

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        return inputs

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.native_pre_call_ran = True


@pytest.mark.asyncio
async def test_pipeline_step_keeps_native_hook_when_opted_out(monkeypatch):
    guardrail = _PolicyOptOutGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [guardrail])

    data = {"messages": [{"role": "user", "content": "hi"}]}
    outcome, _, _, _ = await PipelineExecutor._run_step(
        step=PipelineStep(guardrail="policy-opt-out", on_fail="block", on_pass="allow"),
        mode="pre_call",
        data=data,
        user_api_key_dict=MagicMock(),
        call_type="completion",
        metadata_key="metadata",
    )

    assert outcome == "pass"
    assert guardrail.native_pre_call_ran is True
    assert "guardrail_to_apply" not in data


class _TextReturningGuardrail(CustomGuardrail):
    def __init__(self, returned_texts):
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)
        self.returned_texts = returned_texts

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        return {**inputs, "texts": self.returned_texts}


class _TextTranslation:
    delivers_ended_stream_rewrites = False

    def __init__(self):
        self.seen_guardrail_names = []

    async def process_output_streaming_response(
        self, responses_so_far, guardrail_to_apply, litellm_logging_obj=None, user_api_key_dict=None, request_data=None
    ):
        self.seen_guardrail_names.append(guardrail_to_apply.guardrail_name)
        await guardrail_to_apply.apply_guardrail(
            inputs={"texts": ["hello world"]},
            request_data=request_data or {},
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        return responses_so_far


class _WritingTranslation:
    """Writes the guardrail's text (and tool-call) outputs back into the buffered chunks the way the
    chat/Responses/Messages handlers do on an ended stream."""

    delivers_ended_stream_rewrites = True

    async def process_output_streaming_response(
        self,
        responses_so_far,
        guardrail_to_apply,
        litellm_logging_obj=None,
        user_api_key_dict=None,
        request_data=None,
        deliver_ended_stream_rewrites=False,
    ):
        assert deliver_ended_stream_rewrites is True
        outputs = await guardrail_to_apply.apply_guardrail(
            inputs={"texts": [responses_so_far[0]["text"]], "tool_calls": [dict(responses_so_far[0]["tool_call"])]},
            request_data=request_data or {},
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        responses_so_far[0]["text"] = outputs["texts"][0]
        if len(outputs["tool_calls"]) == 1:
            responses_so_far[0]["tool_call"] = outputs["tool_calls"][0]
        return responses_so_far


class _RefusingTranslation:
    delivers_ended_stream_rewrites = True

    async def process_output_streaming_response(
        self,
        responses_so_far,
        guardrail_to_apply,
        litellm_logging_obj=None,
        user_api_key_dict=None,
        request_data=None,
        deliver_ended_stream_rewrites=False,
    ):
        responses_so_far[0]["text"] = "half-written"
        raise UndeliverableStreamRewrite(guardrail_to_apply.guardrail_name, "the translation refused it")


def _chunk():
    return {"text": "hello world", "tool_call": {"function": {"name": "lookup", "arguments": '{"ssn": "123"}'}}}


async def _run_streaming_step(translation, streaming_chunks=None):
    chunks = [object()] if streaming_chunks is None else streaming_chunks
    return await PipelineExecutor.execute_steps(
        steps=[PipelineStep(guardrail="masker", on_pass="allow", on_fail="next", on_error="next")],
        mode="post_call",
        data={"model": "m"},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="p",
        streaming_chunks=chunks,
        endpoint_translation=translation,
    )


NO_WRITE_BACK_REASON = "this endpoint's streaming pipeline does not write ended-stream rewrites back yet"


def _assert_passed_with_discard_warning(result, caplog, reason):
    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    discard_warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "'masker'" in record.getMessage()
        and "discarded" in record.getMessage()
    ]
    assert len(discard_warnings) == 1
    assert reason in discard_warnings[0]
    assert "text rewrites included" in discard_warnings[0]
    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]


@pytest.mark.asyncio
async def test_streaming_step_discards_text_rewrite_when_translation_lacks_write_back(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_TextReturningGuardrail(["hello [MASKED]"])])
    translation = _TextTranslation()
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(translation, chunks)

    _assert_passed_with_discard_warning(result, caplog, NO_WRITE_BACK_REASON)
    assert chunks == [_chunk()]
    assert translation.seen_guardrail_names == ["masker"]


@pytest.mark.asyncio
async def test_streaming_step_unchanged_texts_in_another_container_allow(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_TextReturningGuardrail(("hello world",))])

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_TextTranslation())

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    assert not any("discarded" in record.getMessage() for record in caplog.records)


class _InPlaceMutatingGuardrail(CustomGuardrail):
    """Rewrites like bedrock/presidio do: rebinds inputs["texts"] on the dict it was handed
    and returns that same dict, so a post-call comparison against inputs sees no change."""

    def __init__(self):
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        inputs["texts"] = ["hello [MASKED]"]
        return inputs


@pytest.mark.asyncio
async def test_streaming_step_in_place_rewrite_is_discarded_without_write_back(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_InPlaceMutatingGuardrail()])
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_TextTranslation(), chunks)

    _assert_passed_with_discard_warning(result, caplog, NO_WRITE_BACK_REASON)
    assert chunks == [_chunk()]


class _TextAndToolCallRewritingGuardrail(CustomGuardrail):
    def __init__(self, rewrite_tool_call):
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)
        self.rewrite_tool_call = rewrite_tool_call

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        tool_calls = (
            [{"function": {"name": "lookup", "arguments": '{"ssn": "[MASKED]"}'}}]
            if self.rewrite_tool_call
            else inputs["tool_calls"]
        )
        return {**inputs, "texts": ["hello [MASKED]"], "tool_calls": tool_calls}


@pytest.mark.asyncio
async def test_streaming_step_delivers_text_rewrite_through_writing_translation(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_TextAndToolCallRewritingGuardrail(rewrite_tool_call=False)])
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_WritingTranslation(), chunks)

    assert result.terminal_action == "allow"
    assert chunks[0]["text"] == "hello [MASKED]"
    assert chunks[0]["tool_call"]["function"]["arguments"] == '{"ssn": "123"}'
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_streaming_step_delivers_tool_call_rewrite_through_writing_translation(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_TextAndToolCallRewritingGuardrail(rewrite_tool_call=True)])
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_WritingTranslation(), chunks)

    assert result.terminal_action == "allow"
    assert chunks[0]["text"] == "hello [MASKED]"
    assert chunks[0]["tool_call"]["function"]["arguments"] == '{"ssn": "[MASKED]"}'
    assert not any("discarded" in record.getMessage() for record in caplog.records)


class _ToolCallDroppingGuardrail(CustomGuardrail):
    def __init__(self):
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        return {**inputs, "texts": ["hello [MASKED]"], "tool_calls": []}


@pytest.mark.asyncio
async def test_streaming_step_discards_whole_rewrite_when_guardrail_drops_a_tool_call(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_ToolCallDroppingGuardrail()])
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_WritingTranslation(), chunks)

    _assert_passed_with_discard_warning(
        result, caplog, "the guardrail returned 0 tool calls for a stream that carried 1"
    )
    assert chunks == [_chunk()]


@pytest.mark.asyncio
async def test_streaming_step_discards_tool_call_rewrite_when_translation_lacks_write_back(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_TextAndToolCallRewritingGuardrail(rewrite_tool_call=True)])
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_TextTranslation(), chunks)

    _assert_passed_with_discard_warning(result, caplog, NO_WRITE_BACK_REASON)
    assert chunks == [_chunk()]


class _ToolCallRefusingTranslation(_WritingTranslation):
    """Writes the text back and refuses a rewritten tool call, as the handlers do when no event of the stream holds it."""

    async def process_output_streaming_response(
        self,
        responses_so_far: list[dict[str, object]],
        guardrail_to_apply: CustomGuardrail,
        litellm_logging_obj: object = None,
        user_api_key_dict: object = None,
        request_data: dict[str, object] | None = None,
        deliver_ended_stream_rewrites: bool = False,
    ) -> list[dict[str, object]]:
        sent: Final = copy.deepcopy(responses_so_far[0]["tool_call"])
        await super().process_output_streaming_response(
            responses_so_far,
            guardrail_to_apply,
            litellm_logging_obj,
            user_api_key_dict,
            request_data,
            deliver_ended_stream_rewrites,
        )
        if responses_so_far[0]["tool_call"] != sent:
            raise UndeliverableStreamRewrite(guardrail_to_apply.guardrail_name, "no event holds the tool call")
        return responses_so_far


class _InPlaceToolCallMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        for tool_call in inputs["tool_calls"]:
            tool_call["function"]["arguments"] = '{"ssn": "[MASKED]"}'
        inputs["texts"] = ["hello [MASKED]"]
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail",
    [_TextAndToolCallRewritingGuardrail(rewrite_tool_call=True), _InPlaceToolCallMaskingGuardrail()],
    ids=["returned", "in-place"],
)
async def test_streaming_step_delivers_the_text_rewrite_when_only_the_tool_call_rewrite_is_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, guardrail: CustomGuardrail
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    chunks: Final = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result: Final = await _run_streaming_step(_ToolCallRefusingTranslation(), chunks)

    assert result.terminal_action == "allow"
    assert chunks == [{**_chunk(), "text": "hello [MASKED]"}]
    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]
    warnings: Final = [record.getMessage() for record in caplog.records if "discarded" in record.getMessage()]
    assert len(warnings) == 1
    assert "'masker'" in warnings[0] and "no event holds the tool call" in warnings[0]
    assert "text rewrites, if any, were delivered" in warnings[0]


class _AlwaysRefusingTranslation(_WritingTranslation):
    async def process_output_streaming_response(
        self,
        responses_so_far: list[dict[str, object]],
        guardrail_to_apply: CustomGuardrail,
        litellm_logging_obj: object = None,
        user_api_key_dict: object = None,
        request_data: dict[str, object] | None = None,
        deliver_ended_stream_rewrites: bool = False,
    ) -> list[dict[str, object]]:
        await super().process_output_streaming_response(
            responses_so_far,
            guardrail_to_apply,
            litellm_logging_obj,
            user_api_key_dict,
            request_data,
            deliver_ended_stream_rewrites,
        )
        raise UndeliverableStreamRewrite(guardrail_to_apply.guardrail_name, "the text cannot be placed either")


@pytest.mark.asyncio
async def test_streaming_step_discards_the_whole_rewrite_when_its_text_is_refused_without_the_tool_calls(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_TextAndToolCallRewritingGuardrail(rewrite_tool_call=True)])
    chunks: Final = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result: Final = await _run_streaming_step(_AlwaysRefusingTranslation(), chunks)

    _assert_passed_with_discard_warning(result, caplog, "the text cannot be placed either")
    assert chunks == [_chunk()]


class _CountingTextMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)
        self.calls = 0

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.calls += 1
        return {**inputs, "texts": ["hello [MASKED]"]}


@pytest.mark.asyncio
async def test_streaming_step_runs_the_guardrail_once_when_it_rewrote_no_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrail: Final = _CountingTextMaskingGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    chunks: Final = [_chunk()]

    result: Final = await _run_streaming_step(_AlwaysRefusingTranslation(), chunks)

    assert result.terminal_action == "allow"
    assert chunks == [_chunk()]
    assert guardrail.calls == 1


class _PhoneMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return json.loads(json.dumps(inputs).replace("212-555-0147", "[MASKED]"))


@pytest.mark.asyncio
async def test_streaming_step_masks_responses_text_beside_a_tool_call_its_stream_cannot_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_PhoneMaskingGuardrail()])
    text: Final = "Call 212-555-0147 now"
    arguments: Final = '{"to": "212-555-0147"}'
    message: Final = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    unmatched_call: Final = {
        "type": "function_call",
        "id": "fc_1",
        "name": "save",
        "arguments": arguments,
        "status": "completed",
    }
    chunks: Final = [
        {"type": "response.output_item.added", "output_index": 0, "item": {**message, "content": []}},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        },
        {"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "text": text},
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.output_item.added", "output_index": 1, "item": {**unmatched_call, "arguments": ""}},
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "output_index": 1,
            "delta": arguments,
        },
        {"type": "response.output_item.done", "output_index": 1, "item": unmatched_call},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "model": "m",
                "status": "completed",
                "output": [message, unmatched_call],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        },
    ]

    result: Final = await _run_streaming_step(OpenAIResponsesHandler(), chunks)

    assert result.terminal_action == "allow"
    assert chunks[1]["delta"] == chunks[2]["text"] == "Call [MASKED] now"
    assert chunks[3]["item"]["content"][0]["text"] == "Call [MASKED] now"
    assert chunks[5]["delta"] == arguments


class _ReasoningPhoneMaskingGuardrail(_PhoneMaskingGuardrail):
    def __init__(self, scans_reasoning: bool) -> None:
        super().__init__()
        self.scans_reasoning: Final = scans_reasoning

    def scans_output_reasoning(self, request_data: Mapping[str, object]) -> bool:
        return self.scans_reasoning


def _anthropic_thinking_stream() -> list[bytes]:
    return _anthropic_sse(
        (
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
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "The caller is 212-555-"},
            },
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "0147."}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-a"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "I will not share it."}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
            {"type": "message_stop"},
        )
    )


def _content_block_deltas(chunks: Sequence[bytes]) -> list[tuple[object, object]]:
    return [
        (event["index"], event["delta"]) for event in _streamed_events(chunks) if event["type"] == "content_block_delta"
    ]


@pytest.mark.asyncio
async def test_streaming_step_masks_messages_thinking_for_a_guardrail_that_scans_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ReasoningPhoneMaskingGuardrail(scans_reasoning=True)])
    chunks: Final = _anthropic_thinking_stream()

    result: Final = await _run_streaming_step(AnthropicMessagesHandler(), chunks)

    assert result.terminal_action == "allow"
    assert _content_block_deltas(chunks) == [
        (0, {"type": "thinking_delta", "thinking": "The caller is [MASKED]."}),
        (0, {"type": "thinking_delta", "thinking": ""}),
        (0, {"type": "signature_delta", "signature": "sig-a"}),
        (1, {"type": "text_delta", "text": "I will not share it."}),
    ]


@pytest.mark.asyncio
async def test_streaming_step_leaves_messages_thinking_as_streamed_for_a_guardrail_that_does_not_scan_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ReasoningPhoneMaskingGuardrail(scans_reasoning=False)])
    chunks: Final = _anthropic_thinking_stream()

    result: Final = await _run_streaming_step(AnthropicMessagesHandler(), chunks)

    assert result.terminal_action == "allow"
    assert chunks == _anthropic_thinking_stream()


@pytest.mark.asyncio
async def test_streaming_step_masks_chat_reasoning_content_for_a_guardrail_that_scans_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    def chunk(delta: Delta, finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-1",
            created=1,
            model="m",
            object="chat.completion.chunk",
            choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
        )

    monkeypatch.setattr(litellm, "callbacks", [_ReasoningPhoneMaskingGuardrail(scans_reasoning=True)])
    chunks: Final = [
        chunk(Delta(reasoning_content="The caller is 212-555-")),
        chunk(Delta(reasoning_content="0147.")),
        chunk(Delta(content="I will not share it."), "stop"),
    ]

    result: Final = await _run_streaming_step(OpenAIChatCompletionsHandler(), chunks)

    assert result.terminal_action == "allow"
    assert [
        (getattr(streamed.choices[0].delta, "reasoning_content", None), streamed.choices[0].delta.content)
        for streamed in chunks
    ] == [("The caller is [MASKED].", None), ("", None), (None, "I will not share it.")]


class _BlockingStreamGuardrail(CustomGuardrail):
    def __init__(self):
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        raise HTTPException(status_code=400, detail={"error": "output blocked"})


def _recorded_guardrail_statuses(result):
    return [
        entry["guardrail_status"]
        for entry in result.modified_data["metadata"]["standard_logging_guardrail_information"]
    ]


@pytest.mark.asyncio
async def test_streaming_step_records_guardrail_information_once_on_mask(monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [_TextReturningGuardrail(["hello [MASKED]"])])

    result = await _run_streaming_step(_WritingTranslation(), [_chunk()])

    assert result.terminal_action == "allow"
    assert _recorded_guardrail_statuses(result) == ["success"]


@pytest.mark.asyncio
async def test_streaming_step_records_the_guardrail_in_the_applied_guardrails_header(monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [_TextReturningGuardrail(["hello [MASKED]"])])

    result = await _run_streaming_step(_WritingTranslation(), [_chunk()])

    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]


class _SelfRecordingGuardrail(_TextReturningGuardrail):
    records_own_guardrail_information = True


@pytest.mark.asyncio
async def test_streaming_step_whose_guardrail_records_its_own_results_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_SelfRecordingGuardrail(["hello world"])])

    result = await _run_streaming_step(_WritingTranslation(), [_chunk()])

    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]


class _LitellmMetadataOpeningGuardrail(CustomGuardrail):
    """Opens ``litellm_metadata`` on the request while scanning, as the A2A translation does."""

    def __init__(self) -> None:
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        request_data["litellm_metadata"] = {"user_api_key_hash": "hashed"}
        return inputs


@pytest.mark.asyncio
async def test_streaming_step_is_named_in_the_metadata_the_request_started_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_LitellmMetadataOpeningGuardrail()])

    result = await _run_streaming_step(_WritingTranslation(), [_chunk()])

    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]
    assert "applied_guardrails" not in result.modified_data["litellm_metadata"]


@pytest.mark.asyncio
async def test_streaming_step_that_flags_the_stream_is_named_when_the_pipeline_moves_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_BlockingStreamGuardrail()])

    result = await _run_streaming_step(_WritingTranslation(), [_chunk()])

    assert [(step.outcome, step.action_taken) for step in result.step_results] == [("fail", "next")]
    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]


@pytest.mark.asyncio
async def test_streaming_step_records_guardrail_information_once_on_block(monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [_BlockingStreamGuardrail()])

    result = await _run_streaming_step(_WritingTranslation(), [_chunk()])

    assert [step.outcome for step in result.step_results] == ["fail"]
    assert _recorded_guardrail_statuses(result) == ["guardrail_intervened"]


def _two_choice_chat_chunks():
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    def chunk(index, content, finish_reason=None):
        return ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[StreamingChoices(index=index, delta=Delta(content=content), finish_reason=finish_reason)],
        )

    return [chunk(0, "pers"), chunk(1, "pers"), chunk(0, "immon", "stop"), chunk(1, "immon", "stop")]


@pytest.mark.asyncio
async def test_streaming_step_delivers_text_rewrites_on_every_choice_of_a_chat_stream(monkeypatch, caplog):
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler

    monkeypatch.setattr(litellm, "callbacks", [_TextReturningGuardrail(["[MASKED]", "[MASKED]"])])
    chunks = _two_choice_chat_chunks()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(OpenAIChatCompletionsHandler(), chunks)

    assert result.terminal_action == "allow"
    assert not any("discarded" in record.getMessage() for record in caplog.records)
    assert [(c.choices[0].index, c.choices[0].delta.content) for c in chunks] == [
        (0, "[MASKED]"),
        (1, "[MASKED]"),
        (0, ""),
        (1, ""),
    ]
    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]


@pytest.mark.asyncio
async def test_streaming_step_restores_chunks_when_translation_refuses_the_rewrite(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "callbacks", [_TextReturningGuardrail(["hello [MASKED]"])])
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_streaming_step(_RefusingTranslation(), chunks)

    _assert_passed_with_discard_warning(result, caplog, "the translation refused it")
    assert chunks == [_chunk()]


class _LegacyHookGuardrail(CustomGuardrail):
    """A guardrail with only the legacy post-call hook: it never defines apply_guardrail."""

    def __init__(self, replacement=None, raises=None, guardrail_name="masker", rewrite_in_place=None):
        super().__init__(guardrail_name=guardrail_name, event_hook="post_call", default_on=True)
        self.replacement = replacement
        self.raises = raises
        self.rewrite_in_place = rewrite_in_place
        self.calls = []

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        self.calls.append({"data": data, "user_api_key_dict": user_api_key_dict, "response": response})
        if self.raises is not None:
            raise self.raises
        if self.rewrite_in_place is not None:
            response["text"] = self.rewrite_in_place
        return self.replacement


class _NativeHooksGuardrail(_LegacyHookGuardrail):
    use_native_lifecycle_hooks = True

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        raise AssertionError("a guardrail that keeps its native hooks never runs apply_guardrail")


class _LegacyScanningTranslation:
    """Stores the assembled response under request_data["response"] before scanning, like the
    chat, Responses, and Messages handlers, hands hooks a route-native shape, and re-extracts one
    text per entry of a replacement's "texts"."""

    delivers_ended_stream_rewrites = True

    def post_call_hook_response(self, response):
        return {"native": True, "text": response["text"], "tool_calls": response["tool_calls"]}

    async def process_output_streaming_response(
        self,
        responses_so_far,
        guardrail_to_apply,
        litellm_logging_obj=None,
        user_api_key_dict=None,
        request_data=None,
        deliver_ended_stream_rewrites=False,
    ):
        request_data.setdefault(
            "response", {"text": responses_so_far[0]["text"], "tool_calls": [dict(responses_so_far[0]["tool_call"])]}
        )
        outputs = await guardrail_to_apply.apply_guardrail(
            inputs={"texts": [responses_so_far[0]["text"]], "tool_calls": [dict(responses_so_far[0]["tool_call"])]},
            request_data=request_data,
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        responses_so_far[0]["text"] = outputs["texts"][0]
        return responses_so_far

    async def process_output_response(
        self, response, guardrail_to_apply, litellm_logging_obj=None, user_api_key_dict=None, request_data=None
    ):
        inputs = {"texts": [response["text"]] if "text" in response else list(response["texts"])}
        if response.get("tool_calls"):
            inputs["tool_calls"] = list(response["tool_calls"])
        await guardrail_to_apply.apply_guardrail(
            inputs=inputs,
            request_data={"response": response},
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        return response


class _ToolOnlyLegacyScanningTranslation(_LegacyScanningTranslation):
    """Like the Messages handler on a tool-only message: the ended-stream scan omits "texts" from
    the inputs, while the non-streaming scan of the same response sends an empty list."""

    async def process_output_streaming_response(
        self,
        responses_so_far,
        guardrail_to_apply,
        litellm_logging_obj=None,
        user_api_key_dict=None,
        request_data=None,
        deliver_ended_stream_rewrites=False,
    ):
        request_data.setdefault("response", {"text": "", "tool_calls": [dict(responses_so_far[0]["tool_call"])]})
        await guardrail_to_apply.apply_guardrail(
            inputs={"tool_calls": [dict(responses_so_far[0]["tool_call"])]},
            request_data=request_data,
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        return responses_so_far

    async def process_output_response(
        self, response, guardrail_to_apply, litellm_logging_obj=None, user_api_key_dict=None, request_data=None
    ):
        await guardrail_to_apply.apply_guardrail(
            inputs={"texts": [], "tool_calls": list(response.get("tool_calls") or [])},
            request_data={"response": response},
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        return response


def _tool_only_chunk():
    return {"text": "", "tool_call": _chunk()["tool_call"]}


def _native(text):
    return {"native": True, "text": text, "tool_calls": [_chunk()["tool_call"]]}


def _legacy_replacement(*texts, tool_calls=None):
    return {"texts": list(texts), "tool_calls": [_chunk()["tool_call"]] if tool_calls is None else tool_calls}


async def _run_legacy_streaming_step(
    monkeypatch, guardrail, chunks, on_fail="block", on_error="next", translation=None
):
    return await _run_legacy_streaming_steps(
        monkeypatch, [guardrail], chunks, on_fail=on_fail, on_error=on_error, translation=translation
    )


async def _run_legacy_streaming_steps(
    monkeypatch, guardrails, chunks, on_fail="block", on_error="next", translation=None
):
    monkeypatch.setattr(litellm, "callbacks", list(guardrails))
    return await PipelineExecutor.execute_steps(
        steps=[
            PipelineStep(
                guardrail=guardrail.guardrail_name,
                on_pass="next" if position + 1 < len(guardrails) else "allow",
                on_fail=on_fail,
                on_error=on_error,
            )
            for position, guardrail in enumerate(guardrails)
        ],
        mode="post_call",
        data={"model": "m"},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="p",
        streaming_chunks=chunks,
        endpoint_translation=_LegacyScanningTranslation() if translation is None else translation,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_class", [_LegacyHookGuardrail, _NativeHooksGuardrail])
async def test_streaming_step_runs_legacy_hook_and_delivers_its_rewrite(monkeypatch, caplog, guardrail_class):
    guardrail = guardrail_class(replacement=_legacy_replacement("[REWRITTEN] hello world"))
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks)

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    assert chunks[0]["text"] == "[REWRITTEN] hello world"
    assert [call["response"] for call in guardrail.calls] == [_native("hello world")]
    assert guardrail.calls[0]["data"]["model"] == "m"
    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_rewrite_made_in_place(monkeypatch, caplog):
    guardrail = _LegacyHookGuardrail(rewrite_in_place="[REWRITTEN] hello world")
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks)

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    assert chunks[0]["text"] == "[REWRITTEN] hello world"
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_streaming_step_passes_untouched_when_legacy_hook_returns_none(monkeypatch, caplog):
    guardrail = _LegacyHookGuardrail(replacement=None)
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks)

    assert result.terminal_action == "allow"
    assert len(guardrail.calls) == 1
    assert chunks == [_chunk()]
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_streaming_step_blocks_with_the_legacy_hook_exception(monkeypatch):
    exc = HTTPException(status_code=400, detail={"error": "output blocked"})
    chunks = [_chunk()]

    result = await _run_legacy_streaming_step(monkeypatch, _LegacyHookGuardrail(raises=exc), chunks)

    assert result.terminal_action == "block"
    assert [step.outcome for step in result.step_results] == ["fail"]
    assert result.original_exception is exc
    assert chunks == [_chunk()]


@pytest.mark.asyncio
async def test_streaming_step_takes_on_error_when_legacy_hook_crashes(monkeypatch):
    chunks = [_chunk()]

    result = await _run_legacy_streaming_step(
        monkeypatch, _LegacyHookGuardrail(raises=ValueError("boom")), chunks, on_error="block"
    )

    assert result.terminal_action == "block"
    assert [step.outcome for step in result.step_results] == ["error"]
    assert result.step_results[0].error_detail == "boom"


@pytest.mark.asyncio
async def test_streaming_step_discards_legacy_rewrite_whose_texts_do_not_line_up(monkeypatch, caplog):
    guardrail = _LegacyHookGuardrail(replacement=_legacy_replacement("split", "in two"))
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks)

    _assert_passed_with_discard_warning(result, caplog, "the legacy hook returned 2 texts for a stream that carried 1")
    assert chunks == [_chunk()]


@pytest.mark.asyncio
async def test_streaming_step_discards_legacy_rewrite_that_drops_the_tool_calls(monkeypatch, caplog):
    guardrail = _LegacyHookGuardrail(replacement=_legacy_replacement("[REWRITTEN] hello world", tool_calls=[]))
    chunks = [_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks)

    _assert_passed_with_discard_warning(
        result, caplog, "the legacy hook returned 0 tool calls for a stream that carried 1"
    )
    assert chunks == [_chunk()]


@pytest.mark.asyncio
async def test_streaming_step_passes_a_tool_only_stream_the_legacy_hook_left_alone(monkeypatch, caplog):
    guardrail = _LegacyHookGuardrail(replacement=None)
    chunks = [_tool_only_chunk()]

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(
            monkeypatch, guardrail, chunks, translation=_ToolOnlyLegacyScanningTranslation()
        )

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    assert result.modified_data["metadata"]["applied_guardrails"] == ["masker"]
    assert chunks == [_tool_only_chunk()]
    assert not any("discarded" in record.getMessage() for record in caplog.records)


class _EmailMaskingLegacyHook(CustomGuardrail):
    def __init__(self):
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        return {
            **response,
            "content": [
                {**block, "text": block["text"].replace("bob@example.com", "[EMAIL]")}
                if block["type"] == "text"
                else block
                for block in response["content"]
            ],
        }


def _sse_frame(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _claude_refusal_sse_stream(text):
    return [
        _sse_frame(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_refused",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-model",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                },
            },
        ),
        _sse_frame(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        _sse_frame(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        _sse_frame("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _sse_frame(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": "refusal",
                    "stop_sequence": None,
                    "stop_details": {"type": "refusal", "category": "cyber", "explanation": "I can't help with that."},
                },
                "usage": {"output_tokens": 2},
            },
        ),
        _sse_frame("message_stop", {"type": "message_stop"}),
    ]


def _streamed_texts(chunks):
    payloads = [json.loads(chunk.decode().split("data: ", 1)[1]) for chunk in chunks]
    return [
        payload["delta"]["text"]
        for payload in payloads
        if payload["type"] == "content_block_delta" and payload["delta"]["type"] == "text_delta"
    ]


@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_mask_of_a_streamed_claude_refusal(monkeypatch, caplog):
    from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler

    chunks = _claude_refusal_sse_stream("Partial answer for bob@example.com")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _run_legacy_streaming_step(
            monkeypatch, _EmailMaskingLegacyHook(), chunks, translation=AnthropicMessagesHandler()
        )

    assert result.terminal_action == "allow"
    assert not any("discarded" in record.getMessage() for record in caplog.records)
    assert _streamed_texts(chunks) == ["Partial answer for [EMAIL]"]


class _NoHooksGuardrail(CustomGuardrail):
    pass


class _PersimmonMaskingLegacyHook(_LegacyHookGuardrail):
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: object
    ) -> object:
        self.calls.append(response)
        return json.loads(json.dumps(response).replace("persimmon", "[MASKED]"))


class _TextRecorder(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="masker", event_hook="post_call", default_on=True)
        self.texts_per_call: list[list[str]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.texts_per_call.append(list(inputs.get("texts", [])))
        return inputs


class _AllTextsInOneCallRecorder(_TextRecorder):
    def scans_all_response_texts_in_one_call(self) -> bool:
        return True


def _reasoning_stream_event(thought: str) -> dict[str, object]:
    return {
        "type": "response.reasoning_summary_text.delta",
        "item_id": "rs_1",
        "output_index": 0,
        "summary_index": 0,
        "delta": thought,
    }


def _reasoning_output_item(*thoughts: str) -> dict[str, object]:
    return {
        "id": "rs_1",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": thought} for thought in thoughts],
    }


def _answer_stream_event(answer: str) -> dict[str, object]:
    return {
        "type": "response.output_text.delta",
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "delta": answer,
    }


def _answer_output_item(answer: str) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": answer}],
    }


@pytest.mark.asyncio
async def test_streaming_step_runs_a_legacy_hook_once_over_a_response_with_reasoning(monkeypatch):
    guardrail = _PersimmonMaskingLegacyHook()
    chunks = [
        _reasoning_stream_event("I think of a persimmon"),
        _answer_stream_event("the fruit is a persimmon"),
        {
            "type": "response.completed",
            "response": {
                "output": [
                    _reasoning_output_item("I think of a persimmon", "a persimmon is orange"),
                    _answer_output_item("the fruit is a persimmon"),
                ]
            },
        },
    ]

    result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks, translation=OpenAIResponsesHandler())

    output = chunks[-1]["response"]["output"]
    assert result.terminal_action == "allow"
    assert len(guardrail.calls) == 1
    assert chunks[0]["delta"] == "I think of a [MASKED]"
    assert chunks[1]["delta"] == "the fruit is a [MASKED]"
    assert [part["text"] for part in output[0]["summary"]] == ["I think of a [MASKED]", "a [MASKED] is orange"]
    assert output[1]["content"][0]["text"] == "the fruit is a [MASKED]"


@pytest.mark.asyncio
async def test_streaming_step_keeps_a_legacy_hook_reasoning_out_of_an_answer_the_envelope_lacks(monkeypatch):
    guardrail = _PersimmonMaskingLegacyHook()
    chunks = [
        _answer_stream_event("the fruit is a persimmon"),
        {"type": "response.completed", "response": {"output": [_reasoning_output_item("I think of a persimmon")]}},
    ]

    result = await _run_legacy_streaming_step(monkeypatch, guardrail, chunks, translation=OpenAIResponsesHandler())

    assert result.terminal_action == "allow"
    assert chunks[0]["delta"] == "the fruit is a persimmon"


@pytest.mark.asyncio
async def test_streaming_step_keeps_a_legacy_hook_mask_when_reasoning_streamed_past_a_cut_short_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrail: Final = _PersimmonMaskingLegacyHook()
    chunks: Final = [
        _reasoning_stream_event("I think of a persimmon"),
        _answer_stream_event("the fruit is a persimmon"),
        {**_reasoning_stream_event("later a persimmon"), "item_id": "rs_2", "output_index": 2},
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "output": [
                    _reasoning_output_item("I think of a persimmon"),
                    _answer_output_item("the fruit is a persimmon"),
                ],
            },
        },
    ]

    result: Final = await _run_legacy_streaming_step(
        monkeypatch, guardrail, chunks, translation=OpenAIResponsesHandler()
    )

    assert result.terminal_action == "allow"
    assert len(guardrail.calls) == 1
    assert chunks[0]["delta"] == "I think of a [MASKED]"
    assert chunks[1]["delta"] == "the fruit is a [MASKED]"


@pytest.mark.asyncio
async def test_streaming_step_sends_all_reasoning_in_one_call_after_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrail: Final = _TextRecorder()
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    chunks: Final = [
        {
            "type": "response.completed",
            "response": {
                "output": [
                    _reasoning_output_item("I think of a fig", "a fig is purple"),
                    _answer_output_item("the fruit is a fig"),
                ]
            },
        },
    ]

    await _run_streaming_step(OpenAIResponsesHandler(), chunks)

    assert guardrail.texts_per_call == [["the fruit is a fig"], ["I think of a fig", "a fig is purple"]]


@pytest.mark.asyncio
async def test_streaming_step_puts_reasoning_in_the_answer_call_of_a_guardrail_that_takes_all_texts_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrail: Final = _AllTextsInOneCallRecorder()
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    chunks: Final = [
        _reasoning_stream_event("I think of a fig"),
        {**_reasoning_stream_event("later a fig"), "item_id": "rs_2", "output_index": 2},
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "output": [_reasoning_output_item("I think of a fig"), _answer_output_item("the fruit is a fig")],
            },
        },
    ]

    await _run_streaming_step(OpenAIResponsesHandler(), chunks)

    assert guardrail.texts_per_call == [["the fruit is a fig", "I think of a fig"]]


class _IteratorAndLegacyHookGuardrail(_LegacyHookGuardrail):
    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for item in response:
            yield item


class _UnscannableRewriteTranslation(_LegacyScanningTranslation):
    """Like the chat handler on a response whose choices are plain dicts: the non-streaming scan
    never hands anything to the guardrail."""

    async def process_output_response(
        self, response, guardrail_to_apply, litellm_logging_obj=None, user_api_key_dict=None, request_data=None
    ):
        return response


def test_streaming_execution_runs_legacy_hooks_only_when_that_hook_is_their_only_streaming_path():
    assert PipelineExecutor.supports_streaming_execution(_LegacyHookGuardrail()) is True
    assert PipelineExecutor.supports_streaming_execution(_NativeHooksGuardrail()) is True
    assert PipelineExecutor.supports_streaming_execution(_IteratorAndLegacyHookGuardrail()) is False
    assert PipelineExecutor.supports_streaming_execution(_NoHooksGuardrail(guardrail_name="neither")) is False


@pytest.mark.asyncio
async def test_streaming_step_discards_a_legacy_rewrite_the_translation_cannot_rescan(monkeypatch, caplog):
    guardrail = _LegacyHookGuardrail(replacement=_legacy_replacement("hello [MASKED]"))
    chunks = [_chunk()]

    result = await _run_legacy_streaming_step(
        monkeypatch, guardrail, chunks, translation=_UnscannableRewriteTranslation()
    )

    _assert_passed_with_discard_warning(result, caplog, "the legacy hook's response could not be rescanned")
    assert chunks == [_chunk()]


_AnthropicHookResponse = dict[str, list[dict[str, object]]]


class _AnthropicTextRewritingLegacyGuardrail(_LegacyHookGuardrail):
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: _AnthropicHookResponse
    ) -> None:
        self.calls.append({"response": copy.deepcopy(response)})
        for block in response["content"]:
            if block["type"] == "text" and isinstance(text := block.get("text"), str):
                block["text"] = "[REWRITTEN] " + text


def _anthropic_web_search_stream() -> list[bytes]:
    result_block: Final = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [
            {"type": "web_search_result", "url": "https://example.test/a", "title": "A", "encrypted_content": ""}
        ],
    }
    events: Final = (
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
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"query": "a"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": result_block},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "hello world"}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )
    return _anthropic_sse(events)


def _anthropic_sse(events: Iterable[Mapping[str, object]]) -> list[bytes]:
    return [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events]


def _anthropic_tool_only_stream() -> list[bytes]:
    return _anthropic_sse(
        (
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
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"ssn"'},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": ': "123"}'},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        )
    )


def _streamed_events(chunks: Sequence[bytes]) -> list[dict[str, object]]:
    return [
        json.loads(line[len("data: ") :])
        for line in b"".join(chunks).decode().splitlines()
        if line.startswith("data: ")
    ]


def _streamed_block_deltas(chunks: Sequence[bytes], index: int, field: str) -> str:
    deltas: Final = (
        event["delta"]
        for event in _streamed_events(chunks)
        if event.get("index") == index and event["type"] == "content_block_delta"
    )
    return "".join(str(delta[field]) for delta in deltas if isinstance(delta, dict))


def _streamed_web_search_results(chunks: Sequence[bytes]) -> list[dict[str, str]]:
    blocks: Final = (
        event["content_block"] for event in _streamed_events(chunks) if event["type"] == "content_block_start"
    )
    results: Final = (
        block["content"] for block in blocks if isinstance(block, dict) and block["type"] == "web_search_tool_result"
    )
    return list(chain.from_iterable(results))


@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_hook_mask_of_web_search_result_titles(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    chunks: Final = _anthropic_web_search_stream()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result: Final = await _run_legacy_streaming_step(
            monkeypatch, _AnthropicMaskingLegacyGuardrail(), chunks, translation=AnthropicMessagesHandler()
        )

    assert [step.outcome for step in result.step_results] == ["pass"]
    assert [(item["title"], item["url"]) for item in _streamed_web_search_results(chunks)] == [
        ("[MASKED]", "https://example.test/a")
    ]
    assert _streamed_block_deltas(chunks, 2, "text") == "[MASKED] world"
    assert not any("discarded" in record.getMessage() for record in caplog.records)


class _AnthropicMaskingLegacyGuardrail(_LegacyHookGuardrail):
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: _AnthropicHookResponse
    ) -> None:
        for block in response["content"]:
            if block["type"] == "text" and isinstance(text := block.get("text"), str):
                block["text"] = text.replace("hello", "[MASKED]")
            if block["type"] in ("tool_use", "mcp_tool_use") and isinstance(tool_input := block.get("input"), dict):
                block["input"] = {key: "[MASKED]" for key in tool_input}
            if block["type"] == "web_search_tool_result" and isinstance(results := block.get("content"), list):
                block["content"] = [{**result, "title": "[MASKED]"} for result in results]
            if block["type"] == "mcp_tool_result" and isinstance(result_text := block.get("content"), str):
                block["content"] = result_text.replace("hello", "[MASKED]")


def _mcp_tool_use_events(tool_input_in_deltas: bool, tool_use_id: str) -> tuple[dict[str, object], ...]:
    start: Final = {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "mcp_tool_use",
            "id": tool_use_id,
            "name": "get_ticket",
            "server_name": "tracker",
            "input": {} if tool_input_in_deltas else {"id": "hello-1"},
        },
    }
    deltas: Final = tuple(
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": part}}
        for part in ('{"id": ', '"hello-1"}')
    )
    return (start, *deltas) if tool_input_in_deltas else (start,)


def _anthropic_mcp_stream(tool_input_in_deltas: bool = False, tool_use_id: str = "mcptoolu_1") -> list[bytes]:
    return _anthropic_sse(
        (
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
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello, checking"}},
            {"type": "content_block_stop", "index": 0},
            *_mcp_tool_use_events(tool_input_in_deltas, tool_use_id),
            {"type": "content_block_stop", "index": 1},
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "mcp_tool_result",
                    "tool_use_id": tool_use_id,
                    "is_error": False,
                    "content": "owner is hello",
                },
            },
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        )
    )


def _streamed_block_start(chunks: Sequence[bytes], index: int) -> object:
    return next(
        event["content_block"]
        for event in _streamed_events(chunks)
        if event["type"] == "content_block_start" and event.get("index") == index
    )


@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_hook_mask_of_streamed_gateway_mcp_blocks(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    chunks: Final = _anthropic_mcp_stream(tool_use_id="litellm_mcp_1_toolu_1")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result: Final = await _run_legacy_streaming_step(
            monkeypatch, _AnthropicMaskingLegacyGuardrail(), chunks, translation=AnthropicMessagesHandler()
        )

    assert [step.outcome for step in result.step_results] == ["pass"]
    assert _streamed_block_deltas(chunks, 0, "text") == "[MASKED], checking"
    assert _streamed_block_start(chunks, 1) == {
        "type": "mcp_tool_use",
        "id": "litellm_mcp_1_toolu_1",
        "name": "get_ticket",
        "server_name": "tracker",
        "input": {"id": "[MASKED]"},
    }
    assert _streamed_block_start(chunks, 2) == {
        "type": "mcp_tool_result",
        "tool_use_id": "litellm_mcp_1_toolu_1",
        "is_error": False,
        "content": "owner is [MASKED]",
    }
    assert "hello" not in b"".join(chunks).decode()
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_hook_mask_of_an_mcp_tool_input_sent_in_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks: Final = _anthropic_mcp_stream(tool_input_in_deltas=True)

    result: Final = await _run_legacy_streaming_step(
        monkeypatch, _AnthropicMaskingLegacyGuardrail(), chunks, translation=AnthropicMessagesHandler()
    )

    assert [step.outcome for step in result.step_results] == ["pass"]
    assert json.loads(_streamed_block_deltas(chunks, 1, "partial_json")) == {"id": "[MASKED]"}
    assert _streamed_block_deltas(chunks, 0, "text") == "[MASKED], checking"


class _LastBlockMaskingLegacyGuardrail(_LegacyHookGuardrail):
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: _AnthropicHookResponse
    ) -> None:
        last_block: Final = response["content"][-1]
        if isinstance(text := last_block.get("text"), str):
            last_block["text"] = text.replace("hello", "[MASKED]")


@pytest.mark.asyncio
async def test_streaming_step_hands_a_last_block_legacy_hook_the_reply_of_an_mcp_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks: Final = _anthropic_mcp_stream()

    result: Final = await _run_legacy_streaming_step(
        monkeypatch, _LastBlockMaskingLegacyGuardrail(), chunks, translation=AnthropicMessagesHandler()
    )

    assert [step.outcome for step in result.step_results] == ["pass"]
    assert _streamed_block_deltas(chunks, 0, "text") == "[MASKED], checking"
    assert _streamed_block_start(chunks, 2) == {
        "type": "mcp_tool_result",
        "tool_use_id": "mcptoolu_1",
        "is_error": False,
        "content": "owner is hello",
    }


@pytest.mark.parametrize(
    "stream, masked_key",
    [(_anthropic_web_search_stream, "query"), (_anthropic_tool_only_stream, "ssn")],
    ids=["web_search_query", "tool_only"],
)
@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_hook_mask_of_a_streamed_tool_input(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stream: Callable[[], list[bytes]],
    masked_key: str,
) -> None:
    chunks: Final = stream()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result: Final = await _run_legacy_streaming_step(
            monkeypatch, _AnthropicMaskingLegacyGuardrail(), chunks, translation=AnthropicMessagesHandler()
        )

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    assert json.loads(_streamed_block_deltas(chunks, 0, "partial_json")) == {masked_key: "[MASKED]"}
    assert "hello" not in b"".join(chunks).decode()
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_streaming_step_delivers_a_legacy_text_rewrite_on_a_web_search_stream(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    guardrail: Final = _AnthropicTextRewritingLegacyGuardrail()
    chunks: Final = _anthropic_web_search_stream()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result: Final = await _run_legacy_streaming_step(
            monkeypatch, guardrail, chunks, translation=AnthropicMessagesHandler()
        )

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass"]
    raw: Final = b"".join(chunks).decode()
    assert "[REWRITTEN] hello world" in raw
    assert '"title": "A"' in raw and '"url": "https://example.test/a"' in raw
    assert not any("discarded" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_later_legacy_step_sees_the_stream_as_the_earlier_step_left_it(monkeypatch):
    masker = _LegacyHookGuardrail(replacement=_legacy_replacement("[REWRITTEN] hello world"))
    auditor = _LegacyHookGuardrail(replacement=None, guardrail_name="auditor")
    chunks = [_chunk()]

    result = await _run_legacy_streaming_steps(monkeypatch, [masker, auditor], chunks, on_fail="next")

    assert result.terminal_action == "allow"
    assert [step.outcome for step in result.step_results] == ["pass", "pass"]
    assert chunks[0]["text"] == "[REWRITTEN] hello world"
    assert [call["response"] for call in masker.calls] == [_native("hello world")]
    assert [call["response"] for call in auditor.calls] == [_native("[REWRITTEN] hello world")]


@pytest.mark.parametrize(
    "clone", [copy.deepcopy, lambda exc: pickle.loads(pickle.dumps(exc))], ids=["deepcopy", "pickle"]
)
def test_undeliverable_stream_rewrite_keeps_its_reason_through_a_copy(clone):
    original = UndeliverableStreamRewrite("masker", "the translation refused it")

    copied = clone(original)

    assert copied.guardrail_name == "masker"
    assert copied.reason == "the translation refused it"
    assert str(copied) == str(original)
    assert str(copied).endswith("cannot be written back to the stream: the translation refused it")


@pytest.mark.parametrize(
    ("on_pass", "on_fail", "on_error", "detect_only"),
    (
        pytest.param("allow", "next", None, True, id="allow-next"),
        pytest.param("next", "allow", "next", True, id="next-allow-next"),
        pytest.param("allow", "next", "allow", True, id="allow-next-allow"),
        pytest.param("allow", "block", None, False, id="on_fail-block"),
        pytest.param("allow", "next", "block", False, id="on_error-block"),
        pytest.param("allow", "modify_response", None, False, id="on_fail-modify_response"),
        pytest.param("modify_response", "next", None, False, id="on_pass-modify_response"),
        pytest.param("block", "next", None, False, id="on_pass-block"),
    ),
)
def test_pipeline_step_is_detect_only_when_no_reachable_action_touches_the_response(
    on_pass: str, on_fail: str, on_error: str | None, detect_only: bool
) -> None:
    step = PipelineStep(guardrail="scanner", on_pass=on_pass, on_fail=on_fail, on_error=on_error)

    assert pipeline_step_is_detect_only(step) is detect_only


@pytest.fixture
def prometheus_logger() -> Iterable[PrometheusLogger]:
    registered_before: Final = list(REGISTRY._collector_to_names)
    for collector in registered_before:
        REGISTRY.unregister(collector)
    yield PrometheusLogger()
    for collector in list(REGISTRY._collector_to_names):
        REGISTRY.unregister(collector)
    for collector in registered_before:
        REGISTRY.register(collector)


def _guardrail_samples(metric_name: str) -> dict[tuple[tuple[str, str], ...], float]:
    samples: Final = chain.from_iterable(metric.samples for metric in REGISTRY.collect())
    return {tuple(sorted(sample.labels.items())): sample.value for sample in samples if sample.name == metric_name}


@pytest.mark.skipif(HTTPException is None, reason="fastapi not installed")
@pytest.mark.asyncio
async def test_pipeline_steps_are_counted_in_the_guardrail_prometheus_metrics(
    monkeypatch: pytest.MonkeyPatch, prometheus_logger: PrometheusLogger
):
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            prometheus_logger,
            AlwaysPassGuardrail(guardrail_name="passes"),
            AlwaysFailGuardrail(guardrail_name="blocks"),
            HttpStatusGuardrail("outage", status_code=503),
            StreamScopedPassGuardrail(guardrail_name="stream-only", stream_scope="streaming"),
        ],
    )

    await PipelineExecutor.execute_steps(
        steps=[
            PipelineStep(guardrail="passes", on_pass="next", on_fail="block"),
            PipelineStep(guardrail="blocks", on_pass="next", on_fail="next"),
            PipelineStep(guardrail="outage", on_pass="next", on_fail="block", on_error="next"),
            PipelineStep(guardrail="stream-only", on_pass="next", on_fail="block"),
            PipelineStep(guardrail="not-configured", on_pass="next", on_fail="next"),
        ],
        mode="pre_call",
        data={"messages": [{"role": "user", "content": "hi"}]},
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="content-safety",
    )

    assert _guardrail_samples("litellm_guardrail_requests_total") == {
        (("guardrail_name", "passes"), ("hook_type", "pre_call"), ("status", "success")): 1.0,
        (("guardrail_name", "blocks"), ("hook_type", "pre_call"), ("status", "intervened")): 1.0,
        (("guardrail_name", "outage"), ("hook_type", "pre_call"), ("status", "error")): 1.0,
    }
    assert _guardrail_samples("litellm_guardrail_errors_total") == {
        (("error_type", "HTTPException"), ("guardrail_name", "outage"), ("hook_type", "pre_call")): 1.0,
    }
    assert _guardrail_samples("litellm_guardrail_latency_seconds_count") == {
        (
            ("error_type", "none"),
            ("guardrail_name", "passes"),
            ("hook_type", "pre_call"),
            ("status", "success"),
        ): 1.0,
        (
            ("error_type", "none"),
            ("guardrail_name", "blocks"),
            ("hook_type", "pre_call"),
            ("status", "intervened"),
        ): 1.0,
        (
            ("error_type", "HTTPException"),
            ("guardrail_name", "outage"),
            ("hook_type", "pre_call"),
            ("status", "error"),
        ): 1.0,
    }


@pytest.mark.asyncio
async def test_pipeline_test_run_is_not_counted_in_the_guardrail_prometheus_metrics(
    monkeypatch: pytest.MonkeyPatch, prometheus_logger: PrometheusLogger
):
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger, AlwaysFailGuardrail(guardrail_name="blocks")])

    result: Final = await policy_endpoints.test_pipeline(
        request=PipelineTestRequest(
            pipeline={"mode": "pre_call", "steps": [{"guardrail": "blocks", "on_pass": "next", "on_fail": "block"}]},
            test_messages=[{"role": "user", "content": "hi"}],
        ),
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert result["terminal_action"] == "block"
    assert _guardrail_samples("litellm_guardrail_requests_total") == {}
    assert _guardrail_samples("litellm_guardrail_latency_seconds_count") == {}


TEAM_A = "team-a"
TEAM_B = "team-b"


def _team_scoped_callback(monkeypatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(
        guardrail={
            "guardrail_id": "id-team-guard",
            "guardrail_name": "team-guard",
            "litellm_params": {
                "guardrail": "generic_guardrail_api",
                "mode": ["pre_call", "post_call"],
                "api_base": "https://callback.example.com",
                "default_on": True,
            },
            "guardrail_info": {},
            "team_id": TEAM_A,
        },
        source="db",
    )
    callback = handler.guardrail_id_to_custom_guardrail["id-team-guard"]
    reply = MagicMock()
    reply.json.return_value = {"action": "NONE"}
    reply.raise_for_status.return_value = None
    post = AsyncMock(return_value=reply)
    callback.async_handler = SimpleNamespace(post=post)
    return post


class _CheckedBodyTranslation:
    delivers_ended_stream_rewrites = False

    async def process_output_streaming_response(
        self, responses_so_far, guardrail_to_apply, litellm_logging_obj=None, user_api_key_dict=None, request_data=None
    ):
        await guardrail_to_apply.apply_guardrail(
            inputs={"texts": ["CHECKED_BODY"]},
            request_data=request_data or {},
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        return responses_so_far


def _team_request(team: str) -> dict:
    return {
        "model": "model-a",
        "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"user_api_key_team_id": team},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("team,expected_calls", [(TEAM_A, 1), (TEAM_B, 0)], ids=["owning_team", "other_team"])
async def test_buffered_stream_step_runs_a_team_guardrail_only_for_its_own_team(monkeypatch, team, expected_calls):
    post = _team_scoped_callback(monkeypatch)

    await PipelineExecutor.execute_steps(
        steps=[PipelineStep(guardrail="team-guard", on_pass="allow", on_fail="block", on_error="next")],
        mode="post_call",
        data=_team_request(team),
        user_api_key_dict=MagicMock(),
        call_type="completion",
        policy_name="p",
        streaming_chunks=[object()],
        endpoint_translation=_CheckedBodyTranslation(),
    )

    assert post.await_count == expected_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("team,expected_calls", [(TEAM_A, 1), (TEAM_B, 0)], ids=["owning_team", "other_team"])
async def test_chat_stream_step_sends_the_reply_only_for_the_owning_team(monkeypatch, team, expected_calls):
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler
    from litellm.types.utils import ModelResponseStream

    post = _team_scoped_callback(monkeypatch)
    chunks = [
        ModelResponseStream(choices=[{"index": 0, "delta": {"content": "CHECKED_BODY"}, "finish_reason": None}]),
        ModelResponseStream(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    ]

    await PipelineExecutor.execute_steps(
        steps=[PipelineStep(guardrail="team-guard", on_pass="allow", on_fail="block", on_error="next")],
        mode="post_call",
        data=_team_request(team),
        user_api_key_dict=UserAPIKeyAuth(),
        call_type="acompletion",
        policy_name="p",
        streaming_chunks=chunks,
        endpoint_translation=OpenAIChatCompletionsHandler(),
    )

    sent = [str(call.kwargs.get("json")) for call in post.await_args_list]
    assert (post.await_count, any("CHECKED_BODY" in body for body in sent)) == (expected_calls, expected_calls == 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("team,expected_calls", [(TEAM_A, 1), (TEAM_B, 0)], ids=["owning_team", "other_team"])
async def test_the_pipeline_preview_runs_a_team_guardrail_for_its_own_team(monkeypatch, team, expected_calls):
    from litellm.proxy.policy_engine import policy_endpoints

    post = _team_scoped_callback(monkeypatch)

    await policy_endpoints.test_pipeline(
        request=policy_endpoints.PipelineTestRequest(
            pipeline={
                "mode": "pre_call",
                "steps": [{"guardrail": "team-guard", "on_pass": "allow", "on_fail": "block"}],
            },
            test_messages=[{"role": "user", "content": "hello"}],
        ),
        user_api_key_dict=UserAPIKeyAuth(team_id=team),
    )

    assert post.await_count == expected_calls
