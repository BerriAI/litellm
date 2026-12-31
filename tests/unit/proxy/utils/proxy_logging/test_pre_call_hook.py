"""Pin ``ProxyLogging.pre_call_hook`` and ``process_pre_call_hook_response``."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from typing import Any, Dict, Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

import litellm
from litellm.caching.caching import DualCache
from litellm.exceptions import RejectedRequestError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.guardrails._content_utils import (
    apply_redacted_messages_back,
    build_inspection_messages,
    has_non_string_content,
)
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.utils import ProxyLogging
from litellm.router_attempt import attempt_kwargs
from litellm.types.guardrails import BlockedWord, ContentFilterAction, ContentFilterPattern, GuardrailEventHooks
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs


def _load(module: str, name: str):
    """The enterprise package is optional; a missing one is not an unclassified hook."""
    import importlib

    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        return None


@pytest.fixture(autouse=True)
def _clear_caps_cache():
    ProxyLogging._callback_capabilities_cache.clear()
    yield
    ProxyLogging._callback_capabilities_cache.clear()


# ---------------------------------------------------------------------------
# process_pre_call_hook_response
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_pre_call_hook_response_dict_returns_response(proxy_logging):
    out = await proxy_logging.process_pre_call_hook_response(
        response={"messages": [{"x": 1}], "model": "m", "temperature": 0.5},
        data={"original": True},
        call_type="completion",
    )
    assert out == {"messages": [{"x": 1}], "model": "m", "temperature": 0.5}


@pytest.mark.asyncio
async def test_process_pre_call_hook_response_string_completion_raises_rejected(proxy_logging):
    with pytest.raises(RejectedRequestError):
        await proxy_logging.process_pre_call_hook_response(
            response="rejected",
            data={"model": "m"},
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_process_pre_call_hook_response_string_other_call_type_raises_http(proxy_logging):
    with pytest.raises(HTTPException) as info:
        await proxy_logging.process_pre_call_hook_response(
            response="bad",
            data={},
            call_type="embeddings",
        )
    assert info.value.status_code == 400


@pytest.mark.asyncio
async def test_process_pre_call_hook_response_exception_reraises(proxy_logging):
    err = RuntimeError("hook said no")
    with pytest.raises(RuntimeError, match="hook said no"):
        await proxy_logging.process_pre_call_hook_response(
            response=err, data={}, call_type="completion"
        )


@pytest.mark.asyncio
async def test_process_pre_call_hook_response_other_type_returns_data(proxy_logging):
    out = await proxy_logging.process_pre_call_hook_response(
        response=12345, data={"a": 1, "b": 2, "c": 3}, call_type="completion"
    )
    assert out == {"a": 1, "b": 2, "c": 3}


# ---------------------------------------------------------------------------
# pre_call_hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pre_call_hook_returns_data_when_no_callbacks(proxy_logging, make_user_api_key_auth, mock_callbacks_disabled):
    data = {"messages": [{"role": "user", "content": "hi"}], "model": "m", "temperature": 0.7}
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=data,
        call_type="completion",
    )
    assert out is data


@pytest.mark.asyncio
async def test_pre_call_hook_returns_none_for_none_data(proxy_logging, make_user_api_key_auth, mock_callbacks_disabled):
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=None,
        call_type="completion",
    )
    assert out is None


@pytest.mark.asyncio
async def test_pre_call_hook_invokes_pre_call_override(proxy_logging, make_user_api_key_auth, monkeypatch):
    captured: Dict[str, Any] = {}

    class _Cb(CustomLogger):
        async def async_pre_call_hook(self, **kwargs):  # type: ignore[override]
            captured.update(kwargs)
            return {"messages": [{"x": "modified"}], "model": "m", "temperature": 0.1}

    monkeypatch.setattr(litellm, "callbacks", [_Cb()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m", "temperature": 0.1},
        call_type="completion",
    )
    snapshot = {
        "out_messages": out["messages"],
        "out_model": out["model"],
        "out_temp": out["temperature"],
        "cb_received_call_type": captured.get("call_type"),
    }
    assert snapshot == {
        "out_messages": [{"x": "modified"}],
        "out_model": "m",
        "out_temp": 0.1,
        "cb_received_call_type": "completion",
    }


@pytest.mark.asyncio
async def test_pre_call_hook_propagates_callback_error_raises(proxy_logging, make_user_api_key_auth, monkeypatch):
    class _BadCb(CustomLogger):
        async def async_pre_call_hook(self, **kwargs):  # type: ignore[override]
            raise RuntimeError("rejected")

    monkeypatch.setattr(litellm, "callbacks", [_BadCb()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    with pytest.raises(RuntimeError, match="rejected"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data={"model": "m"},
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_pre_call_hook_processes_guardrail_metadata_when_no_overrides(proxy_logging, make_user_api_key_auth, mock_callbacks_disabled):
    """Even when no callback overrides exist, ``_process_guardrail_metadata`` runs."""
    data = {"messages": [{"role": "user"}], "model": "m", "metadata": {"guardrails": ["g1"]}}
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    invoked = {}

    def fake_process(d: object, *, skip_guardrails: bool) -> None:
        invoked["data"] = d
        invoked["skip_guardrails"] = skip_guardrails

    proxy_logging._process_guardrail_metadata = fake_process  # type: ignore[assignment]
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=data,
        call_type="completion",
    )
    assert out is data
    assert invoked == {"data": data, "skip_guardrails": False}


@pytest.mark.asyncio
async def test_guardrails_only_skips_non_guardrail_pre_call_callbacks(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """Rate limiters and budget hooks ride this same loop; a content scan must not trip them."""
    calls: list[str] = []

    class _RateLimiterLike(CustomLogger):
        async def async_pre_call_hook(self, **kwargs):  # type: ignore[override]
            calls.append("ran")
            return None

    monkeypatch.setattr(litellm, "callbacks", [_RateLimiterLike()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m"},
        call_type="completion",
        guardrails_only=True,
    )
    assert calls == []

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m"},
        call_type="completion",
    )
    assert calls == ["ran"], "the default path must still run non-guardrail pre-call callbacks"


@pytest.mark.asyncio
async def test_guardrails_only_skips_the_hanging_request_alert(proxy_logging, make_user_api_key_auth, monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [])
    alerting = MagicMock(alerting=True)
    proxy_logging.slack_alerting_instance = alerting

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m"},
        call_type="completion",
        guardrails_only=True,
    )
    alerting.response_taking_too_long.assert_not_called()


@pytest.mark.asyncio
async def test_guardrails_only_skips_prompt_template_rewriting(proxy_logging, make_user_api_key_auth, monkeypatch):
    """A prompt template would rewrite messages, which a per-record content diff would misread."""
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    process = AsyncMock()
    monkeypatch.setattr(proxy_logging, "_process_prompt_template", process)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m", "prompt_id": "p1", "litellm_logging_obj": MagicMock()},
        call_type="acompletion",
        guardrails_only=True,
    )
    process.assert_not_awaited()


@pytest.mark.parametrize(
    "event_hook, expected",
    [("pre_call", True), ("post_call", False), ("during_call", False)],
)
def test_has_pre_call_guardrails_follows_the_guardrail_event_hook(proxy_logging, monkeypatch, event_hook, expected):
    """A post-call-only guardrail must not make callers pay for pre-call work."""
    from litellm.integrations.custom_guardrail import CustomGuardrail

    guardrail = CustomGuardrail(guardrail_name="g", event_hook=event_hook, default_on=True)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])

    assert proxy_logging.has_pre_call_guardrails({}) is expected


def test_has_pre_call_guardrails_is_false_without_callbacks(proxy_logging, monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [])

    assert proxy_logging.has_pre_call_guardrails({}) is False


def test_has_pre_call_guardrails_is_true_for_a_configured_pipeline(proxy_logging, monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [])

    assert proxy_logging.has_pre_call_guardrails({"_guardrail_pipelines": ["p1"]}) is True


@pytest.mark.asyncio
async def test_default_path_still_arms_the_hanging_request_alert(proxy_logging, make_user_api_key_auth, monkeypatch):
    """Pins the other side of the gate: without the flag, the alert must still fire."""
    monkeypatch.setattr(litellm, "callbacks", [])
    alerting = MagicMock(alerting=True)
    alerting.response_taking_too_long = AsyncMock()
    proxy_logging.slack_alerting_instance = alerting

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m"},
        call_type="completion",
    )
    alerting.response_taking_too_long.assert_called_once()


@pytest.mark.asyncio
async def test_default_path_still_applies_prompt_templates(proxy_logging, make_user_api_key_auth, monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    process = AsyncMock()
    monkeypatch.setattr(proxy_logging, "_process_prompt_template", process)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"x": "input"}], "model": "m", "prompt_id": "p1", "litellm_logging_obj": MagicMock()},
        call_type="acompletion",
    )
    process.assert_awaited_once()


@pytest.mark.asyncio
async def test_aresponses_call_type_applies_prompt_templates_before_routing(proxy_logging, make_user_api_key_auth, monkeypatch):
    """The responses surface must process registry prompts pre-routing so credentials follow the swapped model."""
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    process = AsyncMock()
    monkeypatch.setattr(proxy_logging, "_process_prompt_template", process)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"input": "hi", "model": "m", "prompt_id": "p1", "litellm_logging_obj": MagicMock()},
        call_type="aresponses",
    )
    process.assert_awaited_once()


# ---------------------------------------------------------------------------
# enforces_request_content: which CustomLoggers a guardrails-only walk reaches
# ---------------------------------------------------------------------------


class _Enforcer(CustomLogger):
    """Stands in for detect_prompt_injection: judges the payload, so batch records need it."""

    enforces_request_content = True

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        return data


class _Accountant(CustomLogger):
    """Stands in for a rate limiter: counts a request, so it must not see records."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.calls += 1
        return data


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrails_only", [False, True])
async def test_a_content_enforcer_runs_in_both_walks(proxy_logging, monkeypatch, guardrails_only):
    enforcer = _Enforcer()
    monkeypatch.setattr(litellm, "callbacks", [enforcer])

    await proxy_logging.pre_call_hook(
        user_api_key_dict=MagicMock(),
        data={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        call_type="acompletion",
        guardrails_only=guardrails_only,
    )

    assert enforcer.calls == 1


@pytest.mark.asyncio
async def test_an_accounting_hook_is_skipped_by_a_guardrails_only_walk(proxy_logging, monkeypatch):
    """Charging budget or taking a rate-limit slot once per batch record is the bug this prevents."""
    accountant = _Accountant()
    monkeypatch.setattr(litellm, "callbacks", [accountant])

    await proxy_logging.pre_call_hook(
        user_api_key_dict=MagicMock(),
        data={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        call_type="acompletion",
        guardrails_only=True,
    )
    assert accountant.calls == 0

    await proxy_logging.pre_call_hook(
        user_api_key_dict=MagicMock(),
        data={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        call_type="acompletion",
        guardrails_only=False,
    )
    assert accountant.calls == 1, "the online path must be untouched"


def test_has_pre_call_guardrails_counts_a_content_enforcer(proxy_logging, monkeypatch):
    """The batch scan is gated on this, so an enforcer-only proxy must still stream the file."""
    monkeypatch.setattr(litellm, "callbacks", [_Accountant()])
    assert proxy_logging.has_pre_call_guardrails({}) is False

    monkeypatch.setattr(litellm, "callbacks", [_Enforcer()])
    # required: the list keeps length one, so a reused object address could hit a stale entry
    ProxyLogging._callback_capabilities_cache.clear()
    assert proxy_logging.has_pre_call_guardrails({}) is True


@pytest.mark.asyncio
async def test_registered_hooks_do_not_enforce_user_budget(proxy_logging, monkeypatch):
    """
    Personal budget is auth's job (`_user_max_budget_check`), which exempts
    zero-cost models. A hook re-checking the same counter without that
    exemption is what 429'd free models once a user was over budget.
    """
    monkeypatch.setattr(litellm, "callbacks", [])
    with patch("litellm.proxy.proxy_server.prisma_client", None):
        proxy_logging._add_proxy_hooks(llm_router=None)
    ProxyLogging._callback_capabilities_cache.clear()

    over_budget_user = UserAPIKeyAuth(
        api_key="sk-personal",
        user_id="user-over-budget",
        user_max_budget=1.0,
        user_spend=5.0,
        team_id=None,
    )
    data = {"model": "free-model", "messages": [{"role": "user", "content": "hi"}]}

    with patch("litellm.proxy.proxy_server.get_current_spend", new=AsyncMock(return_value=5.0)):
        out = await proxy_logging.pre_call_hook(
            user_api_key_dict=over_budget_user,
            data=data,
            call_type="completion",
        )

    assert out == data


def test_every_pre_call_customlogger_is_deliberately_classified():
    """
    A ledger, so a new hook cannot land unclassified.

    The flag has no forcing function on its own: an enforcement hook added later would simply
    default to False and silently skip batch records, which is the bug this fixes. Adding a
    pre-call CustomLogger now fails here until someone puts it on one side.
    """
    judges_content = {
        "_OPTIONAL_PromptInjectionDetection",
        "_PROXY_AzureContentSafety",
        "ENTERPRISE_BannedKeywords",
        "ENTERPRISE_BlockedUserList",
    }
    counts_or_shapes_the_request = {
        "_PROXY_MaxIterationsHandler",
        "_PROXY_MaxBudgetPerSessionHandler",
        "_PROXY_CacheControlCheck",
        "_PROXY_BatchRedisRequests",
        "_PROXY_SensitiveDataRoutingHandler",
        "ResponsesIDSecurity",
        "MessageThreadOwnership",
        "SkillsInjectionHook",
        "_PROXY_LiteLLMManagedFiles",
        "_PROXY_LiteLLMManagedVectorStores",
    }

    from litellm.proxy.hooks import PROXY_HOOKS

    registered = dict(PROXY_HOOKS)
    for name, cls in (
        ("banned_keywords", _load("litellm.enterprise.enterprise_hooks.banned_keywords", "ENTERPRISE_BannedKeywords")),
        ("blocked_user_check", _load("litellm.enterprise.enterprise_hooks.blocked_user_list", "ENTERPRISE_BlockedUserList")),
        ("detect_prompt_injection", _load("litellm.proxy.hooks.prompt_injection_detection", "OPTIONAL_PromptInjectionDetection")),
        ("azure_content_safety", _load("litellm.proxy.hooks.azure_content_safety", "PROXY_AzureContentSafety")),
    ):
        if cls is not None:
            registered[name] = cls

    unclassified = []
    for cls in registered.values():
        if not (isinstance(cls, type) and issubclass(cls, CustomLogger)):
            continue
        if "async_pre_call_hook" not in cls.__dict__:
            continue
        name = cls.__name__
        if name in judges_content:
            assert cls.enforces_request_content is True, f"{name} judges content but is not marked"
        elif name in counts_or_shapes_the_request:
            assert cls.enforces_request_content is False, f"{name} must not run once per record"
        else:
            unclassified.append(name)

    assert not unclassified, (
        f"pre-call CustomLogger(s) with no recorded classification: {sorted(unclassified)}. "
        "Decide whether each judges the payload (mark it) or counts the request (leave it)."
    )
    assert CustomLogger.enforces_request_content is False


# ---------------------------------------------------------------------------
# scan_raw_request: a guardrail's block decision must not depend on YAML order
# ---------------------------------------------------------------------------


class _RedactingGuardrail(CustomGuardrail):
    """Mirrors a real masking guardrail (e.g. Lakera's advisory mode): mutates
    ``data`` in place and returns None, same as CustomGuardrail's documented
    contract for in-place mutation."""

    def __init__(self, **kwargs):
        kwargs.setdefault("default_on", True)
        kwargs.setdefault("event_hook", GuardrailEventHooks.pre_call)
        super().__init__(guardrail_name="redactor", **kwargs)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: CallTypesLiteral,
    ) -> dict | None:
        for msg in data.get("messages", []):
            if "SECRET" in msg.get("content", ""):
                msg["content"] = msg["content"].replace("SECRET", "[REDACTED]")
        return None


class _BlockOnSecretGuardrail(CustomGuardrail):
    """Blocks the request if any message contains the literal string SECRET."""

    def __init__(self, **kwargs):
        kwargs.setdefault("default_on", True)
        kwargs.setdefault("event_hook", GuardrailEventHooks.pre_call)
        super().__init__(guardrail_name="blocker", **kwargs)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: CallTypesLiteral,
    ) -> dict | None:
        if any("SECRET" in msg.get("content", "") for msg in data.get("messages", [])):
            raise HTTPException(status_code=400, detail="blocked: SECRET detected")
        return None


def _secret_request() -> Dict[str, Any]:
    return {"messages": [{"role": "user", "content": "here is my SECRET"}], "model": "m"}


@pytest.mark.asyncio
async def test_yaml_order_changes_enforcement_without_scan_raw_request(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """Baseline (the bug): declaring the redactor before the blocker lets a
    request through that would have been blocked in the opposite order,
    because the blocker only ever sees the already-redacted content."""
    monkeypatch.setattr(litellm, "callbacks", [_RedactingGuardrail(), _BlockOnSecretGuardrail()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_secret_request(),
        call_type="completion",
    )
    assert "[REDACTED]" in out["messages"][0]["content"]


@pytest.mark.asyncio
async def test_reversed_yaml_order_blocks_the_same_request(proxy_logging, make_user_api_key_auth, monkeypatch):
    """Same two guardrails, opposite declaration order: the blocker now runs
    first against the still-raw content and correctly rejects the request.
    Confirms the baseline test above is a real order-dependence, not a fluke."""
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(), _RedactingGuardrail()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=_secret_request(),
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_scan_raw_request_makes_blocking_order_independent(proxy_logging, make_user_api_key_auth, monkeypatch):
    """Maintainer finding on BerriAI/litellm#34940: with scan_raw_request=True
    on the blocker, declaring the redactor first no longer lets the request
    through -- the blocker evaluates the pre-loop snapshot regardless of its
    position in the guardrails list."""
    monkeypatch.setattr(
        litellm, "callbacks", [_RedactingGuardrail(), _BlockOnSecretGuardrail(scan_raw_request=True)]
    )
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=_secret_request(),
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_scan_raw_request_guardrail_does_not_undo_later_masking(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A scan_raw_request guardrail that passes (its own snapshot has no
    violation) must not affect what a later guardrail in the sequence does to
    the live request -- its own discarded view of the data must not corrupt
    or reset the shared ``data`` object for the rest of the loop. Uses a
    request with no SECRET at all, so the blocker passes cleanly, and a
    separate marker (PII_TOKEN) that only the redactor reacts to."""

    class _PiiRedactor(_RedactingGuardrail):
        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: dict,
            call_type: CallTypesLiteral,
        ) -> dict | None:
            for msg in data.get("messages", []):
                if "PII_TOKEN" in msg.get("content", ""):
                    msg["content"] = msg["content"].replace("PII_TOKEN", "[REDACTED]")
            return None

    monkeypatch.setattr(
        litellm, "callbacks", [_BlockOnSecretGuardrail(scan_raw_request=True), _PiiRedactor()]
    )
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"role": "user", "content": "my PII_TOKEN is here"}], "model": "m"},
        call_type="completion",
    )
    assert "[REDACTED]" in out["messages"][0]["content"]


class _Unpicklable:
    """Mirrors a real otel span: deepcopy always raises, matching what
    safe_deep_copy exists to handle (see litellm_core_utils/core_helpers.py)."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot deepcopy this object")


@pytest.mark.asyncio
async def test_scan_raw_request_snapshot_survives_unpicklable_metadata(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    Bugbot finding on BerriAI/litellm#34940: the scan_raw_request snapshot
    used a bare copy.deepcopy, which raises on request payloads carrying
    unpicklable objects (e.g. metadata["litellm_parent_otel_span"] when
    tracing is enabled) -- failing every guarded request, not just ones
    that actually use scan_raw_request. Must use safe_deep_copy instead.
    """
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(scan_raw_request=True)])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    data = {
        "messages": [{"role": "user", "content": "hello, nothing flagged here"}],
        "model": "m",
        "metadata": {"litellm_parent_otel_span": _Unpicklable()},
    }
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=data,
        call_type="completion",
    )
    assert out is not None


@pytest.mark.asyncio
async def test_scan_raw_request_isolation_survives_unpicklable_top_level_field(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    Bugbot finding on BerriAI/litellm#34940: real proxy requests carry
    data["litellm_logging_obj"] (a Logging instance nesting a live OTel span
    with a real lock) by the time pre_call_hook runs -- a top-level field, not
    inside metadata, so the otel-span placeholder substitution never touches
    it. A whole-dict copy.deepcopy over the entire payload (the previous
    _independent_snapshot) fails on that field on every real request and
    silently falls back to the live, unisolated data with no warning,
    defeating the entire feature in production even though every test above
    passes (none of them set litellm_logging_obj). The isolation guarantee
    (blocking order-independence) must hold even when such a field is
    present.
    """
    monkeypatch.setattr(
        litellm, "callbacks", [_RedactingGuardrail(), _BlockOnSecretGuardrail(scan_raw_request=True)]
    )
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    data = _secret_request()
    data["litellm_logging_obj"] = _Unpicklable()
    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=data,
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_scan_raw_request_snapshot_taken_before_pipelines(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    veria-ai finding on BerriAI/litellm#34940: the raw snapshot was taken
    after _maybe_execute_pipelines ran, so a pipeline that masks content
    ahead of a non-pipelined scan_raw_request guardrail could still hide
    the violation from it. Simulates a pipeline-style rewrite by having
    _maybe_execute_pipelines itself return redacted data, and confirms the
    scan_raw_request blocker still sees the pre-pipeline raw content.
    """

    async def fake_pipelines(self, data, user_api_key_dict, call_type, event_hook, raw_request_snapshot=None):
        for msg in data.get("messages", []):
            if "SECRET" in msg.get("content", ""):
                msg["content"] = msg["content"].replace("SECRET", "[REDACTED]")
        return data, None

    monkeypatch.setattr(ProxyLogging, "_maybe_execute_pipelines", fake_pipelines)
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(scan_raw_request=True)])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=_secret_request(),
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_scan_raw_request_warns_when_guardrail_mutation_discarded(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    veria-ai finding on BerriAI/litellm#34940: scan_raw_request is accepted
    even for a guardrail that mutates the request (e.g. a masking
    integration), silently discarding its redaction and forwarding raw
    content. Config-time rejection isn't generically possible (no marker
    exists for "this guardrail mutates"), so a loud runtime warning is the
    mitigation: confirm it fires when a scan_raw_request guardrail returns
    a modified payload.
    """

    class _MutatingScanner(_RedactingGuardrail):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.scan_raw_request = True

        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: dict,
            call_type: CallTypesLiteral,
        ) -> dict | None:
            for msg in data.get("messages", []):
                msg["content"] = msg["content"].replace("SECRET", "[REDACTED]")
            return data

    from litellm.proxy import utils as proxy_utils_module

    mock_logger = MagicMock()
    monkeypatch.setattr(proxy_utils_module, "verbose_proxy_logger", mock_logger)
    monkeypatch.setattr(litellm, "callbacks", [_MutatingScanner()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_secret_request(),
        call_type="completion",
    )
    mock_logger.warning.assert_called_once()
    assert "scan_raw_request" in str(mock_logger.warning.call_args)


@pytest.mark.asyncio
async def test_scan_raw_request_baseline_does_not_leak_marker_under_safe_memory_mode(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    veria-ai finding on BerriAI/litellm#34940: safe_deep_copy returns the
    original object unchanged when litellm.safe_memory_mode is True, so
    calling the mutating mark_pre_call_hook_ran on the "expected baseline"
    copy actually mutates the shared raw_request_snapshot -- writing this
    guardrail's execution marker into metadata even when should_run_guardrail
    says the guardrail should be skipped for this event. A deployment-level
    guardrail sharing the same guardrail_name would then see the marker via
    _pre_call_hook_already_ran and skip real inspection, a security bypass.
    """
    monkeypatch.setattr(litellm, "safe_memory_mode", True)

    class _SkippedScanner(_BlockOnSecretGuardrail):
        def __init__(self, **kwargs):
            kwargs["default_on"] = False
            super().__init__(scan_raw_request=True, **kwargs)

    callback = _SkippedScanner()
    monkeypatch.setattr(litellm, "callbacks", [callback])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_secret_request(),
        call_type="completion",
    )
    assert callback._pre_call_hook_already_ran(out) is False


@pytest.mark.asyncio
async def test_scan_raw_request_stamps_live_request_when_guardrail_actually_ran(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    Bugbot finding on BerriAI/litellm#34940: a scan_raw_request guardrail only
    stamped mark_pre_call_hook_ran on its own throwaway snapshot copies, never
    on the live request returned to the caller. A later
    async_pre_call_deployment_hook (router-level guardrail re-check) reads
    that marker via _pre_call_hook_already_ran on the live kwargs to decide
    whether to skip re-running the same guardrail -- since it was never
    stamped there, the guardrail runs a second time on live data, doubling
    the external call and re-applying whatever scan_raw_request's contract
    says should be discarded. The live output must carry the marker whenever
    the guardrail actually ran (not skipped).
    """
    callback = _BlockOnSecretGuardrail(scan_raw_request=True)
    monkeypatch.setattr(litellm, "callbacks", [callback])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"role": "user", "content": "nothing flagged here"}], "model": "m"},
        call_type="completion",
    )
    assert callback._pre_call_hook_already_ran(out) is True


@pytest.mark.asyncio
async def test_scan_raw_request_stamps_live_request_in_parallel_path(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    Same Bugbot finding, parallel branch: a guardrail with both
    run_in_parallel=True and scan_raw_request=True is dispatched through
    _run_parallel_pre_call_guardrails, which only stamped the throwaway
    snapshot _input_for built, never the live, shared data object.
    """
    callback = _BlockOnSecretGuardrail(scan_raw_request=True, run_in_parallel=True)
    monkeypatch.setattr(litellm, "callbacks", [callback])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"role": "user", "content": "nothing flagged here"}], "model": "m"},
        call_type="completion",
    )
    assert callback._pre_call_hook_already_ran(out) is True


@pytest.mark.asyncio
async def test_scan_raw_request_does_not_warn_when_guardrail_only_blocks(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    Bugbot finding on BerriAI/litellm#34940: _process_guardrail_callback always
    returns a dict once a guardrail actually runs (it only returns None when
    should_run_guardrail is False), so checking `result is not None` is true on
    every single request -- a correctly configured, non-mutating scan_raw_request
    blocker (like _BlockOnSecretGuardrail here) would warn on every call, not just
    when it actually mutates something.
    """
    from litellm.proxy import utils as proxy_utils_module

    mock_logger = MagicMock()
    monkeypatch.setattr(proxy_utils_module, "verbose_proxy_logger", mock_logger)
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(scan_raw_request=True)])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"messages": [{"role": "user", "content": "nothing flagged here"}], "model": "m"},
        call_type="completion",
    )
    mock_logger.warning.assert_not_called()


@pytest.mark.asyncio
async def test_scan_raw_request_warns_on_in_place_mutation_returning_none(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    _RedactingGuardrail mirrors the common in-place-mutate-and-return-None
    guardrail contract (e.g. real masking integrations). Detecting this case
    correctly requires comparing dict *content*, not object identity: the
    mutated dict is still the exact same object reference the guardrail was
    given, so an identity check (`result is input_data`) would wrongly say
    nothing changed.
    """
    from litellm.proxy import utils as proxy_utils_module

    class _ScanningRedactor(_RedactingGuardrail):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.scan_raw_request = True

    mock_logger = MagicMock()
    monkeypatch.setattr(proxy_utils_module, "verbose_proxy_logger", mock_logger)
    monkeypatch.setattr(litellm, "callbacks", [_ScanningRedactor()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=_secret_request(),
        call_type="completion",
    )
    mock_logger.warning.assert_called_once()
    assert "scan_raw_request" in str(mock_logger.warning.call_args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocker_kwargs",
    [
        pytest.param({}, id="sequential"),
        pytest.param({"scan_raw_request": True}, id="scan_raw_request"),
        pytest.param({"run_in_parallel": True}, id="parallel"),
    ],
)
async def test_pre_call_block_names_the_blocking_guardrail_in_applied_guardrails(
    proxy_logging, make_user_api_key_auth, monkeypatch, blocker_kwargs
):
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(**blocker_kwargs)])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    data = _secret_request()
    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=data,
            call_type="completion",
        )
    assert data["metadata"]["applied_guardrails"] == ["blocker"]


@pytest.mark.asyncio
async def test_pre_call_block_keeps_request_declared_guardrail_in_applied_guardrails(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(default_on=False)])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    data = {**_secret_request(), "metadata": {"guardrails": ["blocker", "declared-post-call"]}}
    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=data,
            call_type="completion",
        )
    assert data["metadata"]["applied_guardrails"] == ["blocker", "declared-post-call"]


@pytest.mark.asyncio
async def test_skip_guardrails_still_runs_non_guardrail_callbacks(proxy_logging, make_user_api_key_auth, monkeypatch):
    accountant = _Accountant()
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(), accountant])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    data = _secret_request()
    out = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=data,
        call_type="completion",
        skip_guardrails=True,
    )
    assert out is data
    assert "SECRET" in out["messages"][0]["content"]
    assert accountant.calls == 1


@pytest.mark.asyncio
async def test_default_walk_still_blocks_on_the_same_setup(proxy_logging, make_user_api_key_auth, monkeypatch):
    accountant = _Accountant()
    monkeypatch.setattr(litellm, "callbacks", [_BlockOnSecretGuardrail(), accountant])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    with pytest.raises(HTTPException, match="blocked"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data=_secret_request(),
            call_type="completion",
        )
    assert accountant.calls == 0


@pytest.mark.asyncio
async def test_guardrails_only_and_skip_guardrails_are_mutually_exclusive(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    with pytest.raises(ValueError, match="mutually exclusive"):
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data={"model": "m"},
            call_type="completion",
            guardrails_only=True,
            skip_guardrails=True,
        )


# ---------------------------------------------------------------------------
# A client-sent litellm_system_prompt is scanned like the system message it becomes
# ---------------------------------------------------------------------------

BLOCKED_KEYWORD: Final = "zebrastripe"
MASKED_EMAIL: Final = "alice.qa@example.com"
HOOK_MASKED_WORD: Final = "bluefinch"
USER_MESSAGE: Final = {"role": "user", "content": "hi"}


def _system_prompt_filter() -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="system-prompt-filter",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        patterns=[ContentFilterPattern(pattern_type="prebuilt", pattern_name="email", action=ContentFilterAction.MASK)],
        blocked_words=[BlockedWord(keyword=BLOCKED_KEYWORD, action=ContentFilterAction.BLOCK)],
    )


def _masked_hook_content(message: dict[str, object]) -> dict[str, object]:
    content: Final = message.get("content")
    if not isinstance(content, str):
        return message
    return {**message, "content": content.replace(HOOK_MASKED_WORD, "[MASKED]")}


class _MessagesReadingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="messages-reader", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        if any(BLOCKED_KEYWORD in str(message.get("content")) for message in data["messages"]):
            raise HTTPException(status_code=400, detail=f"blocked: {BLOCKED_KEYWORD}")
        return {**data, "messages": [_masked_hook_content(message) for message in data["messages"]]}


class _ReminderAppendingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="reminder", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "messages": [*data["messages"], {"role": "user", "content": "Reminder: be kind."}]}


class _MessageReversingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="reverser", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "messages": list(reversed(data["messages"]))}


def _item_text(item: object) -> str:
    return str(item.get("content", item.get("text"))) if isinstance(item, dict) else str(item)


def _masked_item(item: object) -> object:
    if isinstance(item, str):
        return item.replace(HOOK_MASKED_WORD, "[MASKED]")
    if isinstance(item, dict) and isinstance(item.get("content"), str):
        return {**item, "content": item["content"].replace(HOOK_MASKED_WORD, "[MASKED]")}
    if isinstance(item, dict) and isinstance(item.get("text"), str):
        return {**item, "text": item["text"].replace(HOOK_MASKED_WORD, "[MASKED]")}
    return item


class _FieldReadingGuardrail(CustomGuardrail):
    def __init__(self, inspected_field: str) -> None:
        super().__init__(
            guardrail_name=f"{inspected_field}-reader", default_on=True, event_hook=GuardrailEventHooks.pre_call
        )
        self.inspected_field = inspected_field

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        value: Final = data[self.inspected_field]
        items: Final = value if isinstance(value, list) else [value]
        if any(BLOCKED_KEYWORD in _item_text(item) for item in items):
            raise HTTPException(status_code=400, detail=f"blocked: {BLOCKED_KEYWORD}")
        masked: Final = [_masked_item(item) for item in items]
        return {**data, self.inspected_field: masked if isinstance(value, list) else masked[0]}


class _ItemAppendingGuardrail(CustomGuardrail):
    def __init__(self, inspected_field: str, item: object) -> None:
        super().__init__(guardrail_name="item-appender", default_on=True, event_hook=GuardrailEventHooks.pre_call)
        self.inspected_field = inspected_field
        self.item = item

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, self.inspected_field: [*data[self.inspected_field], self.item]}


class _HelperMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="helper-masker", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict | None:
        if has_non_string_content(data):
            return None
        _ = apply_redacted_messages_back(data, [_masked_item(message) for message in build_inspection_messages(data)])
        return data


class _StringPromptGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="string-prompt", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> None:
        prompt: Final = data.get("prompt")
        if isinstance(prompt, str) and BLOCKED_KEYWORD in prompt:
            raise HTTPException(status_code=400, detail=f"blocked: {BLOCKED_KEYWORD}")


class _TextReplacingGuardrail(CustomGuardrail):
    def __init__(self, inspected_field: str) -> None:
        super().__init__(guardrail_name="text-replacer", default_on=True, event_hook=GuardrailEventHooks.pre_call)
        self.inspected_field = inspected_field

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        value: Final = data[self.inspected_field]
        replaced: Final = [*value[:-1], "[REMOVED]"] if isinstance(value, list) else "[REMOVED]"
        return {**data, self.inspected_field: replaced}


class _InputListingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="input-lister", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "input": [{"role": "user", "content": data["input"]}]}


class _BlankLineCollapsingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="blank-line-collapser", default_on=True, event_hook=GuardrailEventHooks.pre_call
        )

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "input": re.sub(r"\n{3,}", "\n\n", data["input"])}


class _MessageCopyingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="message-copier", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        copies: Final = [dict(message) for message in data["messages"]]
        return {**data, "messages": [*copies, {"role": "user", "content": "Reminder: be kind."}]}


class _MessageAddingGuardrail(CustomGuardrail):
    def __init__(self, inspected_field: str, at_start: bool) -> None:
        super().__init__(guardrail_name="message-adder", default_on=True, event_hook=GuardrailEventHooks.pre_call)
        self.inspected_field = inspected_field
        self.at_start = at_start

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        value: Final = data[self.inspected_field]
        items: Final = value if isinstance(value, list) else [value]
        added: Final = [ADDED_MESSAGE, *items] if self.at_start else [*items, ADDED_MESSAGE]
        return {**data, self.inspected_field: added}


class _ClientPromptRejectingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="prompt-rejecter", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> None:
        if data.get("litellm_system_prompt"):
            raise HTTPException(status_code=400, detail="litellm_system_prompt is not allowed on this key")


class _ClientPromptPoppingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="prompt-popper", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {key: value for key, value in data.items() if key != "litellm_system_prompt"}


class _ClientPromptReplacingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="prompt-replacer", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "litellm_system_prompt": "Answer like a pirate."}


class _AdvisingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="advisor", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> None:
        _ = self.inject_advisory_message(data, "Be careful with this request.")


class _PromptSuffixingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="prompt-suffixer", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "prompt": [f"{element}\n\nAnswer briefly." for element in data["prompt"]]}


class _ScanCountingFilter(ContentFilterGuardrail):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.scanned_texts: list[list[str]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        self.scanned_texts.append(list(inputs.get("texts", [])))
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


ADDED_MESSAGE: Final = {"role": "user", "content": "Reminder: be kind."}
CLIENT_PROMPT_SHAPES: Final = (
    pytest.param("acompletion", "messages", [USER_MESSAGE], id="chat"),
    pytest.param("aresponses", "input", [{"role": "user", "content": "hi"}], id="responses-list-input"),
    pytest.param("aresponses", "input", "hi", id="responses-string-input"),
    pytest.param("aresponses", "input", {"role": "user", "content": "hi"}, id="responses-object-input"),
    pytest.param("atext_completion", "prompt", "hi", id="text-completion-string-prompt"),
    pytest.param("atext_completion", "prompt", ["hi", "there"], id="text-completion-list-prompt"),
)


class _RouteTextRewritingGuardrail(CustomGuardrail):
    def __init__(self, inspected_field: str, rewrite: Callable[[object], object]) -> None:
        super().__init__(guardrail_name="route-rewriter", default_on=True, event_hook=GuardrailEventHooks.pre_call)
        self.inspected_field = inspected_field
        self.rewrite = rewrite

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, self.inspected_field: self.rewrite(data[self.inspected_field])}


def _system_content_as_blocks(messages: object) -> object:
    return [
        {**message, "content": [{"type": "text", "text": message["content"]}]}
        if message.get("role") == "system"
        else message
        for message in messages
    ]


def _second_item_as_text(items: object) -> object:
    return [{**items[0], "name": "copied"}, items[1]["content"]]


def _first_item_as_text(items: object) -> object:
    return [items[1]["content"], items[1]]


def _flattened(items: object) -> object:
    return "\n".join(item["content"] for item in items)


def _collapsed(prompts: object) -> object:
    return " ".join(prompts)


class _PromptDroppingRebuilder(CustomGuardrail):
    def __init__(self, replacement: str | None) -> None:
        super().__init__(guardrail_name="prompt-dropper", default_on=True, event_hook=GuardrailEventHooks.pre_call)
        self.replacement = replacement

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        rebuilt: Final = {
            **{key: value for key, value in data.items() if key != "litellm_system_prompt"},
            "messages": copy.deepcopy(data["messages"]) + [ADDED_MESSAGE],
        }
        return rebuilt if self.replacement is None else {**rebuilt, "litellm_system_prompt": self.replacement}


class _DeepCopyAppendingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="deep-copy-appender", default_on=True, event_hook=GuardrailEventHooks.pre_call)

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        return {**data, "messages": copy.deepcopy(data["messages"]) + [ADDED_MESSAGE]}


INTERACTION_SHAPES: Final = (
    pytest.param("hi", id="string"),
    pytest.param([{"role": "user", "content": "hi"}], id="turns"),
    pytest.param([{"type": "text", "text": "hi"}], id="content-parts"),
    pytest.param({"type": "text", "text": "hi"}, id="single-content"),
)


class _TextRecordingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="text-recorder", default_on=True, event_hook=GuardrailEventHooks.pre_call)
        self.received: list[str] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        self.received.extend(inputs.get("texts", []))
        return inputs


ROUTE_SHAPES: Final = (
    pytest.param("aresponses", "input", [{"role": "user", "content": "hi"}], id="responses-list-input"),
    pytest.param("atext_completion", "prompt", ["hi", "there"], id="text-completion-list-prompt"),
    pytest.param("aresponses", "input", "hi", id="responses-string-input"),
    pytest.param("atext_completion", "prompt", "hi", id="text-completion-string-prompt"),
    pytest.param("aresponses", "input", {"role": "user", "content": "hi"}, id="responses-object-input"),
)


async def _pre_call_with(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    guardrail: CustomGuardrail,
    data: dict[str, object],
    call_type: CallTypesLiteral = "acompletion",
    guardrails_only: bool = False,
) -> dict[str, object]:
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    return await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data=data,
        call_type=call_type,
        guardrails_only=guardrails_only,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
async def test_a_blocked_keyword_in_the_client_system_prompt_blocks_a_chat_request(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, call_type: CallTypesLiteral
) -> None:
    with pytest.raises(HTTPException) as blocked:
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _system_prompt_filter(),
            {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
            call_type,
        )

    assert blocked.value.status_code == 400
    assert BLOCKED_KEYWORD in str(blocked.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrails_only", [False, True], ids=["request", "guardrails-only-scan"])
async def test_an_email_in_the_client_system_prompt_comes_back_masked_in_the_field(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, guardrails_only: bool
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Reply to {MASKED_EMAIL}."},
        guardrails_only=guardrails_only,
    )

    assert result["litellm_system_prompt"] == "Reply to [EMAIL_REDACTED]."
    assert result["messages"] == [USER_MESSAGE]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    ["Answer in French.", "", "   "],
    ids=["clean", "empty", "whitespace"],
)
async def test_a_clean_or_blank_client_system_prompt_leaves_the_chat_request_as_sent(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, prompt: str
) -> None:
    messages: Final = [{"role": "system", "content": "Be brief."}, USER_MESSAGE]

    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", "messages": list(messages), "litellm_system_prompt": prompt},
    )

    assert result["messages"] == messages
    assert result["litellm_system_prompt"] == prompt


@pytest.mark.asyncio
async def test_a_guardrail_reading_messages_itself_blocks_a_keyword_in_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(HTTPException, match=BLOCKED_KEYWORD):
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _MessagesReadingGuardrail(),
            {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
        )


@pytest.mark.asyncio
async def test_a_guardrail_reading_messages_itself_masks_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _MessagesReadingGuardrail(),
        {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Mention {HOOK_MASKED_WORD}."},
    )

    assert result["litellm_system_prompt"] == "Mention [MASKED]."
    assert result["messages"] == [USER_MESSAGE]


@pytest.mark.asyncio
async def test_a_hook_that_rebuilds_the_messages_from_copies_still_hands_back_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _MessageCopyingGuardrail(),
        {"model": "agent", "messages": [USER_MESSAGE], "litellm_system_prompt": "Answer in French."},
    )
    call: Final = attempt_kwargs(
        "acompletion",
        result,
        {
            "model_name": "agent",
            "litellm_params": {"model": "openai/gpt-6.2", "litellm_system_prompt": "Answer in German."},
        },
        model_group="agent",
        default_litellm_params={},
        timeout=None,
    )

    assert result["messages"] == [USER_MESSAGE, {"role": "user", "content": "Reminder: be kind."}]
    assert call["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
async def test_a_hook_that_reorders_messages_still_hands_back_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages: Final = [{"role": "system", "content": "Be brief."}, USER_MESSAGE]

    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _MessageReversingGuardrail(),
        {"model": "m", "messages": list(messages), "litellm_system_prompt": "Answer in French."},
    )

    assert result["messages"] == [USER_MESSAGE, {"role": "system", "content": "Be brief."}]
    assert result["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), ROUTE_SHAPES)
async def test_a_hook_reading_the_route_text_blocks_a_keyword_in_the_client_system_prompt(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    with pytest.raises(HTTPException, match=BLOCKED_KEYWORD):
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _FieldReadingGuardrail(field),
            {"model": "m", field: value, "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
            call_type,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), ROUTE_SHAPES)
async def test_a_hook_reading_the_route_text_masks_the_client_system_prompt(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _FieldReadingGuardrail(field),
        {"model": "m", field: value, "litellm_system_prompt": f"Mention {HOOK_MASKED_WORD}."},
        call_type,
    )

    assert result["litellm_system_prompt"] == "Mention [MASKED]."
    assert result[field] == value


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), ROUTE_SHAPES)
async def test_a_clean_client_system_prompt_leaves_the_route_text_as_sent(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
        call_type,
    )

    assert result[field] == value
    assert result["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), ROUTE_SHAPES)
async def test_the_content_filter_blocks_a_keyword_in_the_client_system_prompt_on_every_route_shape(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    with pytest.raises(HTTPException) as blocked:
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _system_prompt_filter(),
            {"model": "m", field: value, "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
            call_type,
        )

    assert BLOCKED_KEYWORD in str(blocked.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), ROUTE_SHAPES)
async def test_the_content_filter_masks_the_client_system_prompt_on_every_route_shape(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", field: value, "litellm_system_prompt": f"Reply to {MASKED_EMAIL}."},
        call_type,
    )

    assert result["litellm_system_prompt"] == "Reply to [EMAIL_REDACTED]."
    assert result[field] == value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "field", "value", "guarded"),
    [
        pytest.param(
            "aresponses",
            "input",
            "My email is bob.qa@example.com",
            "My email is [EMAIL_REDACTED]",
            id="responses-string-input",
        ),
        pytest.param(
            "atext_completion",
            "prompt",
            "My email is bob.qa@example.com",
            "My email is [EMAIL_REDACTED]",
            id="text-completion-string-prompt",
        ),
        pytest.param(
            "atext_completion",
            "prompt",
            ["My email is bob.qa@example.com", "hi"],
            ["My email is [EMAIL_REDACTED]", "hi"],
            id="text-completion-list-prompt",
        ),
    ],
)
async def test_the_content_filter_masks_the_client_system_prompt_and_the_route_text_and_hands_both_back(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
    guarded: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", field: value, "litellm_system_prompt": f"Reply to {MASKED_EMAIL}."},
        call_type,
    )

    assert result["litellm_system_prompt"] == "Reply to [EMAIL_REDACTED]."
    assert result[field] == guarded


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["Answer in French.\n", "Answer in French.\n\n", "Answer\n\n\nin French.\n\n\n"])
@pytest.mark.parametrize(
    ("call_type", "field", "value"),
    [
        pytest.param("aresponses", "input", "\nhi\n\nthere", id="responses-string-input"),
        pytest.param("atext_completion", "prompt", "\n\nhi", id="text-completion-string-prompt"),
        pytest.param("atext_completion", "prompt", ["\nhi", "there\n\n"], id="text-completion-list-prompt"),
    ],
)
async def test_a_client_system_prompt_and_route_text_with_blank_lines_come_back_exactly_as_sent(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
    prompt: str,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", field: value, "litellm_system_prompt": prompt},
        call_type,
    )

    assert result[field] == value
    assert result["litellm_system_prompt"] == prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "field", "value", "guardrail", "folded"),
    [
        pytest.param(
            "aresponses", "input", "hi", _TextReplacingGuardrail("input"), "[REMOVED]", id="responses-string-input"
        ),
        pytest.param(
            "aresponses",
            "input",
            "hi",
            _InputListingGuardrail(),
            [{"role": "user", "content": "Answer in French.\n\nhi"}],
            id="responses-string-input-made-a-list",
        ),
        pytest.param(
            "acompletion",
            "messages",
            [USER_MESSAGE],
            _RouteTextRewritingGuardrail("messages", _system_content_as_blocks),
            [{"role": "system", "content": [{"type": "text", "text": "Answer in French."}]}, USER_MESSAGE],
            id="chat-system-content-made-blocks",
        ),
        pytest.param(
            "aresponses",
            "input",
            {"role": "user", "content": "hi"},
            _RouteTextRewritingGuardrail("input", _second_item_as_text),
            [{"role": "system", "content": "Answer in French.", "name": "copied"}, "hi"],
            id="responses-object-input-rebuilt",
        ),
        pytest.param(
            "aresponses",
            "input",
            [{"role": "user", "content": "hi"}],
            _RouteTextRewritingGuardrail("input", _flattened),
            "Answer in French.\nhi",
            id="responses-list-input-flattened",
        ),
        pytest.param(
            "aresponses",
            "input",
            [{"role": "user", "content": "hi"}],
            _RouteTextRewritingGuardrail("input", _first_item_as_text),
            ["hi", {"role": "user", "content": "hi"}],
            id="responses-list-input-copy-replaced-by-text",
        ),
        pytest.param(
            "atext_completion",
            "prompt",
            ["hi", "there"],
            _RouteTextRewritingGuardrail("prompt", _collapsed),
            "Answer in French.\n\nhi Answer in French.\n\nthere",
            id="text-completion-list-prompt-collapsed",
        ),
        pytest.param(
            "atext_completion",
            "prompt",
            "hi",
            _TextReplacingGuardrail("prompt"),
            "[REMOVED]",
            id="text-completion-string-prompt",
        ),
        pytest.param(
            "atext_completion",
            "prompt",
            ["hi", "there"],
            _TextReplacingGuardrail("prompt"),
            ["Answer in French.\n\nhi", "[REMOVED]"],
            id="text-completion-list-prompt",
        ),
    ],
)
async def test_a_hook_that_rewrites_the_route_text_keeps_the_client_system_prompt_folded(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
    guardrail: CustomGuardrail,
    folded: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        guardrail,
        {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
        call_type,
    )

    call: Final = attempt_kwargs(
        "acompletion",
        result,
        {
            "model_name": "m",
            "litellm_params": {"model": "openai/gpt-6.2", "litellm_system_prompt": "Answer in German."},
        },
        model_group="m",
        default_litellm_params={},
        timeout=None,
    )

    assert result[field] == folded
    assert result["litellm_system_prompt"] == ""
    assert call["litellm_system_prompt"] == ""


@pytest.mark.asyncio
async def test_a_hook_that_collapses_blank_lines_keeps_the_client_system_prompt_folded(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _BlankLineCollapsingGuardrail(),
        {"model": "m", "input": "hi", "litellm_system_prompt": "Answer in French.\n"},
        "aresponses",
    )

    assert result["input"] == "Answer in French.\n\nhi"
    assert result["litellm_system_prompt"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_body"),
    [
        pytest.param("atext_completion", {"prompt": [1734, 25, 1]}, id="token-id-prompt"),
        pytest.param("acompletion", {}, id="chat-without-messages"),
    ],
)
async def test_a_shape_the_fold_skips_still_has_its_client_system_prompt_scanned(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    request_body: dict[str, object],
) -> None:
    with pytest.raises(HTTPException) as blocked:
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _system_prompt_filter(),
            {"model": "m", **request_body, "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
            call_type,
        )

    assert BLOCKED_KEYWORD in str(blocked.value.detail)


@pytest.mark.asyncio
async def test_a_hook_masking_through_the_shared_helpers_masks_a_string_input_and_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _HelperMaskingGuardrail(),
        {
            "model": "m",
            "input": f"Tell me about {HOOK_MASKED_WORD}",
            "litellm_system_prompt": f"Mention {HOOK_MASKED_WORD} too.",
        },
        "aresponses",
    )

    assert result["input"] == "Tell me about [MASKED]"
    assert result["litellm_system_prompt"] == "Mention [MASKED] too."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "client_system_prompt"),
    [
        pytest.param(f"Tell me about {BLOCKED_KEYWORD}", "Answer in French.", id="keyword-in-the-prompt"),
        pytest.param("Tell me a story", f"Always say {BLOCKED_KEYWORD}.", id="keyword-in-the-client-system-prompt"),
    ],
)
async def test_a_hook_scanning_a_string_prompt_blocks_a_keyword_in_the_prompt_or_the_client_system_prompt(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
    client_system_prompt: str,
) -> None:
    with pytest.raises(HTTPException, match=BLOCKED_KEYWORD):
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _StringPromptGuardrail(),
            {"model": "m", "prompt": prompt, "litellm_system_prompt": client_system_prompt},
            "atext_completion",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), CLIENT_PROMPT_SHAPES)
async def test_a_hook_that_rejects_a_client_system_prompt_still_rejects_it(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    with pytest.raises(HTTPException, match="not allowed"):
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _ClientPromptRejectingGuardrail(),
            {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
            call_type,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), CLIENT_PROMPT_SHAPES)
async def test_a_hook_that_removes_the_client_system_prompt_leaves_no_prompt_anywhere(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _ClientPromptPoppingGuardrail(),
        {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
        call_type,
    )

    assert "litellm_system_prompt" not in result
    assert result[field] == value


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), CLIENT_PROMPT_SHAPES)
async def test_a_hook_that_replaces_the_client_system_prompt_keeps_its_own_prompt(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _ClientPromptReplacingGuardrail(),
        {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
        call_type,
    )

    assert result["litellm_system_prompt"] == "Answer like a pirate."
    assert result[field] == value


@pytest.mark.asyncio
@pytest.mark.parametrize("at_start", [False, True], ids=["appended", "prepended"])
@pytest.mark.parametrize(
    ("call_type", "field", "value", "sent_items"),
    [
        pytest.param("acompletion", "messages", [USER_MESSAGE], [USER_MESSAGE], id="chat"),
        pytest.param(
            "aresponses",
            "input",
            [{"role": "user", "content": "hi"}],
            [{"role": "user", "content": "hi"}],
            id="responses-list-input",
        ),
        pytest.param(
            "aresponses",
            "input",
            {"role": "user", "content": "hi"},
            [{"role": "user", "content": "hi"}],
            id="responses-object-input",
        ),
    ],
)
async def test_a_hook_that_adds_a_message_keeps_the_client_system_prompt_in_the_field(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
    sent_items: list[object],
    at_start: bool,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _MessageAddingGuardrail(field, at_start),
        {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
        call_type,
    )

    assert result["litellm_system_prompt"] == "Answer in French."
    assert result[field] == ([ADDED_MESSAGE, *sent_items] if at_start else [*sent_items, ADDED_MESSAGE])


@pytest.mark.asyncio
async def test_an_advisory_appended_to_a_string_input_keeps_the_client_system_prompt_in_the_field(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _AdvisingGuardrail(),
        {"model": "m", "input": "hi", "litellm_system_prompt": "Answer in French."},
        "aresponses",
    )

    assert result["litellm_system_prompt"] == "Answer in French."
    assert result["input"] == "hi\n\nBe careful with this request."


@pytest.mark.asyncio
async def test_text_appended_to_every_list_prompt_keeps_the_client_system_prompt_in_the_field(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _PromptSuffixingGuardrail(),
        {"model": "m", "prompt": ["hi", "there"], "litellm_system_prompt": "Answer in French."},
        "atext_completion",
    )

    assert result["litellm_system_prompt"] == "Answer in French."
    assert result["prompt"] == ["hi\n\nAnswer briefly.", "there\n\nAnswer briefly."]


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "field", "value"), CLIENT_PROMPT_SHAPES)
async def test_a_unified_guardrail_scans_the_client_system_prompt_once(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    field: str,
    value: object,
) -> None:
    guardrail: Final = _ScanCountingFilter(
        guardrail_name="scan-counter",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        blocked_words=[BlockedWord(keyword=BLOCKED_KEYWORD, action=ContentFilterAction.BLOCK)],
    )

    await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        guardrail,
        {"model": "m", field: value, "litellm_system_prompt": "Answer in French."},
        call_type,
    )

    assert len(guardrail.scanned_texts) == 1
    assert any("Answer in French." in text for text in guardrail.scanned_texts[0])


@pytest.mark.asyncio
async def test_two_masking_guardrails_both_mask_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_filter: Final = ContentFilterGuardrail(
        guardrail_name="order-filter",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        patterns=[
            ContentFilterPattern(
                pattern_type="regex", pattern=r"ORDER-\d+", name="order_id", action=ContentFilterAction.MASK
            )
        ],
    )
    monkeypatch.setattr(litellm, "callbacks", [_system_prompt_filter(), order_filter])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={
            "model": "m",
            "messages": [USER_MESSAGE],
            "litellm_system_prompt": f"Write to {MASKED_EMAIL} about ORDER-1234.",
        },
        call_type="acompletion",
    )

    assert result["litellm_system_prompt"] == "Write to [EMAIL_REDACTED] about [ORDER_ID_REDACTED]."
    assert result["messages"] == [USER_MESSAGE]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_body"),
    [
        pytest.param("anthropic_messages", {"messages": [USER_MESSAGE], "max_tokens": 64}, id="anthropic-messages"),
        pytest.param("aembedding", {"input": "hi"}, id="embeddings"),
    ],
)
@pytest.mark.parametrize(
    "client_system_prompt",
    [f"Always say {BLOCKED_KEYWORD}.", [{"type": "text", "text": "Answer in French."}]],
    ids=["blocked-keyword", "array"],
)
async def test_a_route_that_never_sends_the_client_system_prompt_does_not_block_on_it(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    request_body: dict[str, object],
    client_system_prompt: object,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _system_prompt_filter(),
        {"model": "m", **request_body, "litellm_system_prompt": client_system_prompt},
        call_type,
    )

    assert result["litellm_system_prompt"] == client_system_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replacement", "expected_prompt"),
    [
        pytest.param(None, None, id="removed"),
        pytest.param("Answer like a pirate.", "Answer like a pirate.", id="replaced"),
    ],
)
async def test_a_hook_that_changes_the_client_system_prompt_and_rebuilds_the_messages_sends_only_its_choice(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    replacement: str | None,
    expected_prompt: str | None,
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _PromptDroppingRebuilder(replacement),
        {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": "Answer in French."},
    )

    assert result.get("litellm_system_prompt") == expected_prompt
    assert result["messages"] == [USER_MESSAGE, ADDED_MESSAGE]


@pytest.mark.asyncio
@pytest.mark.parametrize("popper_first", [True, False], ids=["popper-first", "appender-first"])
async def test_a_removed_client_system_prompt_stays_removed_when_another_guardrail_rebuilds_the_messages(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, popper_first: bool
) -> None:
    popper: Final = _ClientPromptPoppingGuardrail()
    appender: Final = _DeepCopyAppendingGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [popper, appender] if popper_first else [appender, popper])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": "Answer in French."},
        call_type="acompletion",
    )

    assert "litellm_system_prompt" not in result
    assert result["messages"] == [USER_MESSAGE, ADDED_MESSAGE]


@pytest.mark.asyncio
async def test_a_removed_client_system_prompt_whose_masked_copy_was_rebuilt_away_fails_the_request(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_system_prompt_filter(), _PromptDroppingRebuilder(None)])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    with pytest.raises(ProxyException) as failed:
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(),
            data={"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Reply to {MASKED_EMAIL}."},
            call_type="acompletion",
        )

    assert failed.value.code == "500"
    assert "litellm_system_prompt" in failed.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("value", INTERACTION_SHAPES)
async def test_a_hook_reading_interaction_input_blocks_a_keyword_in_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    with pytest.raises(HTTPException, match=BLOCKED_KEYWORD):
        await _pre_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _FieldReadingGuardrail("input"),
            {"model": "m", "input": value, "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
            "acreate_interaction",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("value", INTERACTION_SHAPES)
async def test_a_hook_reading_interaction_input_masks_the_client_system_prompt(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _FieldReadingGuardrail("input"),
        {"model": "m", "input": value, "litellm_system_prompt": f"Mention {HOOK_MASKED_WORD}."},
        "acreate_interaction",
    )

    assert result["litellm_system_prompt"] == "Mention [MASKED]."
    assert result["input"] == value


@pytest.mark.asyncio
@pytest.mark.parametrize("value", INTERACTION_SHAPES)
async def test_a_clean_client_system_prompt_leaves_interaction_input_as_sent(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    result: Final = await _pre_call_with(
        proxy_logging,
        make_user_api_key_auth,
        monkeypatch,
        _FieldReadingGuardrail("input"),
        {"model": "m", "input": value, "litellm_system_prompt": "Answer in French."},
        "acreate_interaction",
    )

    assert result["input"] == value
    assert result["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
async def test_a_masking_guardrail_after_a_rebuild_leaves_the_client_system_prompt_once_and_masked(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_DeepCopyAppendingGuardrail(), _system_prompt_filter()])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    result: Final = await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Reply to {MASKED_EMAIL}."},
        call_type="acompletion",
    )

    assert result["litellm_system_prompt"] == ""
    assert result["messages"] == [
        {"role": "system", "content": "Reply to [EMAIL_REDACTED]."},
        USER_MESSAGE,
        ADDED_MESSAGE,
    ]


@pytest.mark.asyncio
async def test_a_later_guardrail_never_receives_the_unmasked_client_system_prompt_after_a_rebuild(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = _TextRecordingGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [_system_prompt_filter(), _DeepCopyAppendingGuardrail(), recorder])
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)

    await proxy_logging.pre_call_hook(
        user_api_key_dict=make_user_api_key_auth(),
        data={"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Reply to {MASKED_EMAIL}."},
        call_type="acompletion",
    )

    assert "Reply to [EMAIL_REDACTED]." in recorder.received
    assert not any(MASKED_EMAIL in text for text in recorder.received)


@pytest.mark.parametrize(
    "request_data, expected",
    [
        ({"metadata": {"_guardrail_pipelines": ["p1"]}}, True),
        ({"metadata": {"user_id": "u"}, "litellm_metadata": {"_guardrail_pipelines": ["p1"]}}, True),
        ({"metadata": {"_guardrail_pipelines": 5}}, True),
        ({"metadata": {"user_id": "u"}}, False),
    ],
    ids=["pipeline-in-metadata", "pipeline-in-litellm-metadata", "non-list-pipeline-value", "no-pipeline"],
)
def test_request_has_pre_call_guardrails_reads_pipelines_from_both_metadata_buckets(
    proxy_logging, monkeypatch, request_data, expected
):
    monkeypatch.setattr(litellm, "callbacks", [])

    assert proxy_logging.request_has_pre_call_guardrails(request_data) is expected


@pytest.mark.asyncio
async def test_stored_prompt_on_responses_logs_role_less_input_items(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.prompts.prompt_registry import IN_MEMORY_PROMPT_REGISTRY
    from litellm.types.prompts.init_prompts import PromptLiteLLMParams, PromptSpec

    monkeypatch.setattr(IN_MEMORY_PROMPT_REGISTRY, "IN_MEMORY_PROMPTS", {})
    monkeypatch.setattr(IN_MEMORY_PROMPT_REGISTRY, "prompt_id_to_custom_prompt", {})
    IN_MEMORY_PROMPT_REGISTRY.initialize_prompt(
        PromptSpec(
            prompt_id="weather_prompt",
            litellm_params=PromptLiteLLMParams(
                prompt_id="weather_prompt",
                prompt_integration="dotprompt",
                dotprompt_content="---\nmodel: gpt-4o\n---\nSystem: Answer in one short sentence",
            ),
        )
    )
    client_input: Final = [
        {"role": "user", "content": "What is the weather in Bogota?"},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Bogota"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": 14}'},
    ]
    data: Final = {"model": "gpt-4o", "input": list(client_input)}
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=list(client_input),
        stream=False,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-id",
        function_id="function-id",
    )

    await proxy_logging._process_prompt_template(
        data=data,
        litellm_logging_obj=logging_obj,
        prompt_id="weather_prompt",
        prompt_version=None,
        call_type="aresponses",
    )

    expected: Final = [{"role": "system", "content": "Answer in one short sentence"}, *client_input]
    assert data["input"] == expected
    assert logging_obj.model_call_details["messages"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "front_matter, call_type, route, body_fields, is_allowed",
    [
        ("model: pinned-bedrock", "acompletion", "/v1/chat/completions", {"aws_region_name": "us-west-2"}, False),
        (
            "model: pinned-bedrock",
            "acompletion",
            "/v1/chat/completions",
            {"aws_access_key_id": None, "aws_secret_access_key": None, "aws_session_token": None},
            False,
        ),
        ("model: pinned-bedrock", "aresponses", "/v1/responses", {"aws_region_name": "us-west-2"}, False),
        ("model: region-optin", "acompletion", "/v1/chat/completions", {"aws_region_name": "us-west-2"}, True),
        ("model: pinned-bedrock\naws_region_name: us-west-2", "acompletion", "/v1/chat/completions", {}, True),
        (
            "model: region-optin,pinned-bedrock",
            "acompletion",
            "/v1/chat/completions",
            {"aws_region_name": "us-west-2"},
            False,
        ),
        (
            "model: region-optin,pinned-bedrock",
            "acompletion",
            "/v1/chat/completions",
            {"aws_region_name": "us-west-2", "api_key": ""},
            False,
        ),
        ("model: region-optin,pinned-bedrock", "aresponses", "/v1/responses", {"aws_region_name": "us-west-2"}, True),
        (
            "model: region-optin,pinned-bedrock",
            "aresponses",
            "/cursor/chat/completions",
            {"aws_region_name": "us-west-2"},
            True,
        ),
        (
            "model: region-optin,pinned-bedrock",
            "acompletion",
            "/queue/chat/completions",
            {"aws_region_name": "us-west-2"},
            True,
        ),
    ],
    ids=[
        "template_swaps_in_pinned_group_with_body_region",
        "template_swaps_in_pinned_group_with_null_body_keys",
        "responses_template_swaps_in_pinned_group",
        "template_swaps_in_opted_in_group",
        "template_sets_its_own_region",
        "chat_batches_a_comma_template_model_into_a_pinned_member",
        "chat_batches_a_comma_template_model_when_the_body_api_key_is_blank",
        "responses_serves_a_comma_named_opted_in_group_whole",
        "cursor_responses_body_serves_a_comma_named_opted_in_group_whole",
        "queued_chat_serves_a_comma_named_opted_in_group_whole",
    ],
)
async def test_body_aws_fields_are_judged_against_the_model_a_prompt_template_swaps_in(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    front_matter: str,
    call_type: CallTypesLiteral,
    route: str,
    body_fields: dict[str, object],
    is_allowed: bool,
) -> None:
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import ProxyException
    from litellm.proxy.prompts.prompt_registry import IN_MEMORY_PROMPT_REGISTRY
    from litellm.types.prompts.init_prompts import PromptLiteLLMParams, PromptSpec

    bedrock_params: Final = {
        "model": "bedrock/us.anthropic.claude-haiku-5-5",
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
    }
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": "pinned-bedrock", "litellm_params": bedrock_params},
                {
                    "model_name": "region-optin",
                    "litellm_params": {**bedrock_params, "configurable_clientside_auth_params": ["aws_region_name"]},
                },
                {
                    "model_name": "region-optin,pinned-bedrock",
                    "litellm_params": {**bedrock_params, "configurable_clientside_auth_params": ["aws_region_name"]},
                },
                {"model_name": "openai-chat", "litellm_params": {"model": "openai/gpt-6-luna"}},
            ]
        ),
    )
    proxy_logging.slack_alerting_instance = MagicMock(alerting=None)
    monkeypatch.setattr(IN_MEMORY_PROMPT_REGISTRY, "IN_MEMORY_PROMPTS", {})
    monkeypatch.setattr(IN_MEMORY_PROMPT_REGISTRY, "prompt_id_to_custom_prompt", {})
    IN_MEMORY_PROMPT_REGISTRY.initialize_prompt(
        PromptSpec(
            prompt_id="swap_prompt",
            litellm_params=PromptLiteLLMParams(
                prompt_id="swap_prompt",
                prompt_integration="dotprompt",
                dotprompt_content=f"---\n{front_matter}\n---\nSystem: Answer in one short sentence",
            ),
        )
    )
    messages: Final = [{"role": "user", "content": "hi"}]
    prompt_input: Final = {"input": "hi"} if call_type == "aresponses" else {"messages": list(messages)}
    data: Final = {
        "model": "openai-chat",
        **prompt_input,
        "prompt_id": "swap_prompt",
        "litellm_logging_obj": Logging(
            model="openai-chat",
            messages=list(messages),
            stream=False,
            call_type=call_type,
            start_time=datetime(2026, 1, 1),
            litellm_call_id="call-id",
            function_id="function-id",
        ),
        **body_fields,
    }

    if is_allowed:
        result: Final = await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(request_route=route), data=data, call_type=call_type
        )
        assert result is not None and result["model"] != "openai-chat"
        return
    with pytest.raises(ProxyException) as rejection:
        await proxy_logging.pre_call_hook(
            user_api_key_dict=make_user_api_key_auth(request_route=route), data=data, call_type=call_type
        )
    assert int(rejection.value.code) == 401
    assert next(iter(body_fields)) in str(rejection.value)
