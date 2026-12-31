"""
Unit tests for TPM rate limit for concurrent requests

Verifies token-reservation pattern:
- Concurrent requests cannot all observe "under limit" before any of them
  has incremented the counter (atomic reservation via
  ``atomic_check_and_increment_by_n``).
- After a successful request, the counter is reconciled to actual usage.
- After a failed request, the full reservation is released.

The reservation path delegates atomicity to ``atomic_check_and_increment_by_n``,
which uses Redis Lua when available and an asyncio-locked in-memory check
otherwise. These tests exercise the in-memory fallback so they run without
Redis.
"""

import asyncio
import base64
import copy
import io
import json
import math
import time
import tracemalloc
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial, reduce
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

import httpx
import pytest
import respx
import soundfile as sf
from fastapi import HTTPException
from PIL import Image

import litellm
from litellm import Router, get_model_info, token_counter
from litellm.caching.caching import DualCache
from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.integrations.generic_prompt_management.generic_prompt_manager import GenericPromptManager
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, Patch, on
from litellm.litellm_core_utils.ptu_shares import PTUTeamCeiling
from litellm.llms.custom_llm import CustomLLM
from litellm.litellm_core_utils.token_counter import UnsupportedContentTypeError, estimate_image_tokens
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    DEFAULT_AUDIO_TOKEN_ESTIMATE,
    PROJECT_ITPM_DESCRIPTOR_KEY,
    RequestedOutputs,
    _request_stash,
    atomic_check_and_increment_by_n,
    group_returns_every_output,
    resolve_returned_outputs,
)
from litellm.proxy.utils import InternalUsageCache, hash_token
from litellm.redis.stores.rate_limits import CounterIncrement, RateLimitScope
from litellm.types.router import (
    CustomRoutingStrategyBase,
    GenericLiteLLMParams,
    PreRoutingHookResponse,
    RouterGeneralSettings,
)
from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch
from litellm.types.llms.openai import AllMessageValues
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import (
    CredentialItem,
    GenericGuardrailAPIInputs,
    ModelResponse,
    StandardCallbackDynamicParams,
    Usage,
)
from tests._support.rust_parallel_request_limiter import (
    PROXY_MaxParallelRequestsHandler_v3 as RateLimitHandler,
)
from tests._support.rust_parallel_request_limiter import (
    estimate_input_and_output_tokens,
    estimate_tokens_for_request,
    get_request_stash,
)
from tests.unit.redis.stores.fake_rate_limits import FakeRateLimits


@pytest.fixture
def rate_limiter():
    cache = DualCache()
    handler = RateLimitHandler(internal_usage_cache=InternalUsageCache(cache))
    return handler, cache


@dataclass
class PipelineRecordingRateLimits(FakeRateLimits):
    connected: bool = False
    pipelined: list[CounterIncrement] = field(default_factory=list)

    async def increment_many(self, increments: Sequence[CounterIncrement]) -> None:
        self.pipelined.extend(increments)
        await super().increment_many(increments)


@pytest.fixture
def recording_rate_limiter():
    cache = DualCache()
    rate_limits = PipelineRecordingRateLimits()
    handler = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache),
        rate_limit_store=rate_limits.store(),
    )
    return handler, cache, rate_limits.pipelined


@pytest.fixture(autouse=True)
def _isolated_request_stash():
    token = _request_stash.set(None)
    yield
    _request_stash.reset(token)


@pytest.mark.asyncio
async def test_token_reservation_prevents_concurrent_bypass(rate_limiter):
    """
    With a 100 TPM limit and 5 concurrent requests each estimated at ~50+ tokens,
    upfront reservation must reject the late arrivals — not let all 5 through.
    Exercises the in-memory fallback in ``atomic_check_and_increment_by_n``.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-test-key")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        tpm_limit=100,
    )

    request_data = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {
                "role": "user",
                "content": "Hello, this is a test message for concurrent bypass testing.",
            }
        ],
        "max_tokens": 50,
    }

    async def make_request(request_id: int) -> dict[str, Any]:
        data = request_data.copy()
        try:
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=cache,
                data=data,
                call_type="",
            )
            return {
                "request_id": request_id,
                "success": True,
                "reserved_tokens": get_request_stash().reserved_tokens,
            }
        except Exception as e:
            return {
                "request_id": request_id,
                "success": False,
                "error": str(e),
                "status_code": getattr(e, "status_code", None),
            }

    tasks = [make_request(i) for i in range(5)]
    results = await asyncio.gather(*tasks)

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    rate_limited = [r for r in failed if r.get("status_code") == 429]

    assert len(rate_limited) > 0, (
        f"Expected some rate-limited requests but all {len(successful)} succeeded — "
        f"the concurrent bypass bug is still present."
    )


@pytest.mark.asyncio
async def test_no_leak_on_over_limit_rejection(rate_limiter):
    """
    When a reservation would exceed the TPM limit, the counter must NOT be
    bumped. Otherwise rejected requests would silently consume quota with no
    path to refund (the failure callback only fires after the reservation
    was successfully stashed).
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-no-leak"),
        tpm_limit=10,  # tiny limit, easy to blow past
    )
    tokens_counter = RateLimitScope("api_key", user_api_key_dict.api_key).counter("tokens")

    # Reservation will estimate >> 10 tokens, so this should be rejected.
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "x" * 200}],
        "max_tokens": 200,
    }

    estimated = estimate_tokens_for_request(handler, data=data)
    assert estimated > user_api_key_dict.tpm_limit, (
        "Test assumes the reservation amount blows past the limit; "
        f"estimated={estimated}, limit={user_api_key_dict.tpm_limit}"
    )

    with pytest.raises(Exception, match="Limit type: tokens\\. Current limit") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="",
        )
    assert getattr(exc_info.value, "status_code", None) == 429

    # The reservation bump (estimated_tokens) must NOT have committed. The
    # counter may carry a tiny pre-existing bump from should_rate_limit's
    # per-request +1 sliding-window logic, but it must be far below the
    # reservation amount — proving the all-or-nothing primitive rolled back
    # cleanly on rejection.
    cached_value = handler.rate_limits.local((tokens_counter,))[0]
    cached_int = int(cached_value or 0)
    assert cached_int < estimated, (
        f"Reservation leaked: counter={cached_int} after rejection of an estimated_tokens={estimated} reservation."
    )


@pytest.mark.asyncio
async def test_should_rate_limit_does_not_inflate_tokens_counter(rate_limiter):
    """
    The pre-call sliding-window check (`should_rate_limit`) must not bump the
    `:tokens` counter. That counter is owned exclusively by the atomic
    TPM reservation; double-handling shrinks the effective TPM
    budget by 1 per concurrent in-flight request.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-no-tokens-inflation")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        rpm_limit=100,
        tpm_limit=10_000,
    )

    tokens_counter = RateLimitScope("api_key", api_key).counter("tokens")

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
    }

    estimated = estimate_tokens_for_request(handler, data=data)

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    cached = int(handler.rate_limits.local((tokens_counter,))[0] or 0)

    # The :tokens counter should reflect ONLY the reservation amount — not
    # an additional +1 from the should_rate_limit pre-pass.
    assert cached == estimated, (
        f"Expected :tokens counter to equal the reservation ({estimated}) "
        f"with no +1 inflation from should_rate_limit, got {cached}"
    )


@pytest.mark.asyncio
async def test_concurrent_burst_within_tpm_budget_all_succeed(rate_limiter):
    """
    With a TPM limit comfortably above (N concurrent × per-request reservation),
    all N requests must succeed. Pre-fix the should_rate_limit +1-per-key
    inflation could 429 late arrivals on tight budgets.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-burst-budget"),
        tpm_limit=1000,
        rpm_limit=100,
    )

    request_data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "x" * 40}],  # ~10 input tokens
        "max_tokens": 100,
    }

    estimated_per_request = estimate_tokens_for_request(handler, data=request_data)
    n_concurrent = 3
    # Sanity: total reservation must fit within tpm_limit and we want enough
    # headroom that any +1 inflation would NOT push us over.
    assert estimated_per_request * n_concurrent < user_api_key_dict.tpm_limit

    async def make_request(request_id: int):
        data = request_data.copy()
        try:
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=cache,
                data=data,
                call_type="",
            )
            return True
        except Exception:
            return False

    results = await asyncio.gather(*[make_request(i) for i in range(n_concurrent)])

    assert all(results), (
        f"All {n_concurrent} requests should fit within tpm_limit="
        f"{user_api_key_dict.tpm_limit} (estimated_per_request="
        f"{estimated_per_request}), but only {sum(results)} succeeded — "
        f"the should_rate_limit :tokens-counter inflation bug is back."
    )


@pytest.mark.asyncio
async def test_estimate_tokens_uses_max_tokens_when_explicit(rate_limiter):
    """When max_tokens is set explicitly, reservation should equal input + max_tokens."""
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={
            "messages": [{"role": "user", "content": "abcd" * 4}],  # 16 chars ~ 4 tokens
            "max_tokens": 25,
        },
    )
    # input ~= 16/4 = 4 tokens; max_tokens = 25; total ~= 29
    assert estimate == 4 + 25


@pytest.mark.asyncio
async def test_estimate_tokens_honors_explicit_zero_max_tokens(rate_limiter):
    """
    Regression for a Greptile finding: explicit_max_tokens was resolved via
    `data.get("max_tokens") or data.get("max_completion_tokens") or
    data.get("max_output_tokens")`, so an explicit 0 in the first field was
    falsy and fell through to the next field (or the no-max_tokens floor),
    silently discarding a caller's explicit zero-output request.
    """
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={
            "messages": [{"role": "user", "content": "abcd" * 4}],  # 16 chars ~ 4 tokens
            "max_tokens": 0,
        },
    )
    assert estimate == 4, f"expected input-only reservation (4) for an explicit max_tokens=0, got {estimate}"


@pytest.mark.asyncio
async def test_estimate_tokens_honors_explicit_zero_max_output_tokens_for_responses(
    rate_limiter,
):
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={
            "input": "describe this image in detail",  # 29 chars ~ 7 tokens
            "max_output_tokens": 0,
        },
        min_configured_tpm_limit=40,
        call_type="aresponses",
    )
    assert estimate == 23


@pytest.mark.asyncio
async def test_estimate_tokens_zero_for_empty_embeddings(rate_limiter):
    """Embeddings have no output budget — reservation should equal input only."""
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={"input": "hello world"},  # 11 chars
    )
    # input ~= 11/4 = 2 tokens (max(1, 11//4)); max_tokens = 0
    assert estimate == 2


@pytest.mark.asyncio
async def test_contentless_request_reserves_minimum(rate_limiter):
    """
    A contentless request (no messages/prompt/input — e.g. /responses,
    tool-call continuations) must still hit the atomic counter so concurrent
    contentless requests don't all observe "under limit". Pre-fix the
    `has_estimable_content` short-circuit skipped the reservation entirely
    and post-call reconciliation provided no backpressure.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-contentless")
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, tpm_limit=2)

    tokens_counter = RateLimitScope("api_key", api_key).counter("tokens")

    # Two contentless requests should consume two slots of the 2-token
    # budget. The third must 429.
    for _ in range(2):
        data = {"model": "gpt-3.5-turbo"}
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="",
        )
        assert get_request_stash().reserved_tokens == 1, "Contentless request should reserve the floor of 1 token"

    counter_after_two = int(handler.rate_limits.local((tokens_counter,))[0] or 0)
    assert counter_after_two == 2, (
        f"After two contentless requests at the floor, the api_key tokens counter should be 2, got {counter_after_two}"
    )

    with pytest.raises(Exception, match="Limit type: tokens\\. Current limit") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data={"model": "gpt-3.5-turbo"},
            call_type="",
        )
    assert getattr(exc_info.value, "status_code", None) == 429, (
        "Third contentless request must be rate-limited; pre-fix it would have bypassed the TPM check entirely."
    )


@pytest.mark.asyncio
async def test_reservation_released_on_proxy_rejection(rate_limiter):
    """
    If the request is rejected after the pre-call reservation succeeds but
    before the LLM call (e.g. a downstream guardrail/auth hook raises),
    `async_post_call_failure_hook` must release the reservation. Otherwise
    the tokens leak — `async_log_failure_event` is a litellm completion
    callback and never fires for proxy-side rejections.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-leak-fix")
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, tpm_limit=1000)

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )
    reserved = get_request_stash().reserved_tokens
    assert reserved > 0

    tokens_counter = RateLimitScope("api_key", api_key).counter("tokens")
    counter_after_reserve = int(handler.rate_limits.local((tokens_counter,))[0] or 0)
    assert counter_after_reserve == reserved

    # Simulate a downstream guardrail rejecting the request.
    await handler.async_post_call_failure_hook(
        request_data=data,
        original_exception=Exception("guardrail rejected"),
        user_api_key_dict=user_api_key_dict,
    )

    counter_after_release = int(handler.rate_limits.local((tokens_counter,))[0] or 0)
    assert counter_after_release == 0, (
        f"Reservation leaked: counter={counter_after_release} after proxy-level rejection refund (expected 0)."
    )
    assert get_request_stash().reservation_released is True, (
        "Released flag must be set to prevent async_log_failure_event from double-refunding."
    )


@pytest.mark.asyncio
async def test_token_rate_limit_headers_present_in_stored_response(rate_limiter):
    """
    With `skip_tpm_check=True` on the RPM sliding-window pass, token statuses
    only come from the TPM reservation. They must be merged into the stashed
    rate-limit response so the post-call hook can emit
    `x-ratelimit-{key}-remaining-tokens` / `-limit-tokens` headers to the
    client.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-headers")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        rpm_limit=100,
        tpm_limit=10_000,
    )

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 20,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    response = get_request_stash().rate_limit_response
    assert isinstance(response, dict), "Expected the stashed rate-limit response to be set after pre-call"

    statuses = response.get("statuses") or []
    token_statuses = [s for s in statuses if s.get("rate_limit_type") == "tokens"]
    request_statuses = [s for s in statuses if s.get("rate_limit_type") == "requests"]

    assert token_statuses, (
        f"Token rate-limit status missing from stored response. Without it, "
        f"x-ratelimit-*-tokens headers never reach the client. Got "
        f"statuses: {[(s.get('descriptor_key'), s.get('rate_limit_type')) for s in statuses]}"
    )
    assert request_statuses, (
        "RPM rate-limit status was clobbered by the TPM merge — both must coexist in the stored response."
    )

    # The token status carries the limit and a positive remaining budget.
    api_key_tokens = next(
        (s for s in token_statuses if s.get("descriptor_key") == "api_key"),
        None,
    )
    assert api_key_tokens is not None, f"api_key token status absent: {token_statuses}"
    assert api_key_tokens["current_limit"] == 10_000
    assert api_key_tokens["limit_remaining"] >= 0


@pytest.mark.asyncio
async def test_estimate_tokens_floor_caps_at_smallest_configured_tpm(rate_limiter):
    """
    Regression: with a small configured TPM cap and no max_tokens, the
    output-budget floor must be capped at a fraction of that limit so the
    reservation alone can't trip the limit.
    """
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={"messages": [{"role": "user", "content": "hello"}]},
        min_configured_tpm_limit=1000,
    )
    # input ~= 5//4 = 1 token; output floor capped at 1000//4 = 250;
    # total ~= 251 (well under 1000).
    assert estimate <= 1000 // 2, f"With TPM=1000, reservation must stay well under the limit; got {estimate}"
    assert estimate >= 1, "Estimate must be at least the call-site floor of 1"


@pytest.mark.asyncio
async def test_estimate_tokens_floor_unchanged_for_large_tpm(rate_limiter):
    """
    Large TPM budgets must keep the 1024-token floor so a stream of small
    concurrent requests can't collectively bypass the limit.
    """
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={"messages": [{"role": "user", "content": "hello"}]},
        min_configured_tpm_limit=100_000,
    )
    # input ~= 1; output floor = min(1024, 100_000//4=25_000) = 1024;
    # total ~= 1025.
    assert estimate == 1 + 1024


@pytest.mark.asyncio
async def test_estimate_tokens_floor_unchanged_when_kwarg_omitted(rate_limiter):
    """
    Callers that don't pass min_configured_tpm_limit (legacy path, tests that
    stub the estimator) must observe the pre-fix floor.
    """
    handler, _cache = rate_limiter

    estimate = estimate_tokens_for_request(
        handler,
        data={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert estimate == 1 + 1024


@pytest.mark.asyncio
async def test_small_tpm_cap_admits_no_max_tokens_request(rate_limiter):
    """
    Regression (end-to-end at the hook level): a project-level model_tpm_limit
    of 1000 with a tiny no-max_tokens request must not 429 on the first call.
    Pre-fix the 1024-token floor tripped OVER_LIMIT against the 1000-token cap
    on every request.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-small-tpm")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-small-tpm",
        project_metadata={
            "model_tpm_limit": {"gpt-3.5-turbo": 1000},
            "model_rpm_limit": {"gpt-3.5-turbo": 60},
        },
    )

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
    }

    # Must not raise — pre-fix this was a 429.
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    reserved = get_request_stash().reserved_tokens
    assert reserved > 0, "Reservation should have been stashed"
    assert reserved <= 1000 // 2, f"Capped floor must keep the reservation well under the 1000 TPM cap; got {reserved}"


@pytest.mark.asyncio
async def test_small_tpm_cap_injects_matching_max_tokens(rate_limiter):
    """
    When a small TPM cap forces the no-max_tokens floor below the baseline,
    the hook must also write data['max_tokens'] = capped_floor so the actual
    model output is bounded by the reservation. Without this cap, concurrent
    no-max_tokens generations can spend past the TPM limit before post-call
    reconciliation runs.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-small-tpm-cap"),
        project_id="proj-small-tpm-cap",
        project_metadata={
            "model_tpm_limit": {"gpt-3.5-turbo": 1000},
        },
    )

    data: dict = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    assert data.get("max_tokens") == 1000 // 4, (
        f"Capped floor must be written to max_tokens to bound the actual model output; got {data.get('max_tokens')}"
    )


@pytest.mark.asyncio
async def test_large_tpm_cap_does_not_inject_max_tokens(rate_limiter):
    """
    A TPM cap that doesn't constrain the floor must not silently inject
    max_tokens — that would change behaviour for tenants who already have
    plenty of budget.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-large-tpm-cap"),
        project_id="proj-large-tpm-cap",
        project_metadata={
            "model_tpm_limit": {"gpt-3.5-turbo": 100_000},
        },
    )

    data: dict = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    assert "max_tokens" not in data, f"Large TPM caps should leave max_tokens alone; got {data.get('max_tokens')}"


@pytest.mark.asyncio
async def test_small_tpm_cap_preserves_explicit_max_tokens(rate_limiter):
    """
    Explicit max_tokens from the caller must never be overwritten by the
    bypass mitigation — the user already declared their budget.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-explicit-max-tokens"),
        project_id="proj-explicit-max-tokens",
        project_metadata={
            "model_tpm_limit": {"gpt-3.5-turbo": 1000},
        },
    )

    data: dict = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 500,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    assert data["max_tokens"] == 500


@pytest.mark.asyncio
async def test_project_otpm_reservation_prevents_concurrent_bypass(rate_limiter):
    """
    Bedrock Mantle-style OTPM: with a 100 OTPM limit and 5 concurrent
    requests each reserving 50+ output tokens, upfront reservation must
    reject the late arrivals -- not let all 5 through. Exercises the
    in-memory fallback in ``atomic_check_and_increment_by_n`` for the
    project-scoped ITPM/OTPM descriptors specifically.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-otpm-bypass"),
        project_id="proj-mantle-bypass",
        project_metadata={
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 100},
        },
    )

    request_data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
    }

    async def make_request(request_id: int) -> dict[str, Any]:
        data = request_data.copy()
        try:
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=cache,
                data=data,
                call_type="",
            )
            return {"request_id": request_id, "success": True}
        except Exception as e:
            return {
                "request_id": request_id,
                "success": False,
                "status_code": getattr(e, "status_code", None),
            }

    results = await asyncio.gather(*[make_request(i) for i in range(5)])

    successful = [r for r in results if r["success"]]
    rate_limited = [r for r in results if not r["success"] and r.get("status_code") == 429]

    assert len(rate_limited) > 0, f"Expected some OTPM-rate-limited requests but all {len(successful)} succeeded."


@pytest.mark.asyncio
async def test_project_otpm_rejects_multiple_completion_candidates(rate_limiter):
    handler, cache = rate_limiter
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-otpm-multiple-candidates"),
        project_id="proj-multiple-candidates",
        project_metadata={
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 500},
        },
    )
    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 100,
        "n": 10,
    }

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="acompletion",
        )

    assert getattr(exc_info.value, "status_code", None) == 429


@pytest.mark.asyncio
async def test_project_otpm_reserves_largest_conflicting_output_cap(rate_limiter):
    handler, cache = rate_limiter
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-otpm-conflicting-caps"),
        project_id="proj-conflicting-caps",
        project_metadata={
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 50},
        },
    )
    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 1,
        "max_completion_tokens": 100,
    }

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="acompletion",
        )

    assert getattr(exc_info.value, "status_code", None) == 429


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type",
    ["agenerate_content", "agenerate_content_stream"],
)
@pytest.mark.parametrize("config_field", ["config", "generationConfig", "generation_config"])
async def test_project_otpm_rejects_google_genai_native_output_cap(
    rate_limiter,
    call_type,
    config_field,
):
    handler, cache = rate_limiter
    model = "gemini/gemini-3-flash-preview"
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-google-genai-native-otpm"),
        project_id="project-google-genai-native-otpm",
        project_metadata={"model_otpm_limit": {model: 50}},
    )

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data={
                "model": model,
                "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
                config_field: {"maxOutputTokens": 100},
            },
            call_type=call_type,
        )

    assert getattr(exc_info.value, "status_code", None) == 429


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type",
    ["agenerate_content", "agenerate_content_stream"],
)
@pytest.mark.parametrize("candidate_count_field", ["candidateCount", "candidate_count"])
@pytest.mark.parametrize("config_field", ["config", "generationConfig", "generation_config"])
async def test_project_otpm_rejects_google_genai_native_candidate_count(
    rate_limiter,
    call_type,
    candidate_count_field,
    config_field,
):
    handler, cache = rate_limiter
    model = "gemini/gemini-3-flash-preview"
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-google-genai-native-candidate-count"),
        project_id="project-google-genai-native-candidate-count",
        project_metadata={"model_otpm_limit": {model: 150}},
    )

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data={
                "model": model,
                "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
                config_field: {
                    "maxOutputTokens": 50,
                    candidate_count_field: 4,
                },
            },
            call_type=call_type,
        )

    assert getattr(exc_info.value, "status_code", None) == 429


class _NativeGenerateContentLLM(CustomLLM):
    async def agenerate_content(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: GenericLiteLLMParams,
        logging_obj: object,
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Mapping[str, object]:
        return {}


class _StreamGenerateContentLLM(CustomLLM):
    async def agenerate_content_stream(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: GenericLiteLLMParams,
        logging_obj: object,
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> AsyncIterator[Mapping[str, object]]:
        yield {}


@pytest.fixture
def genai_custom_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [
            {"provider": "genai_native_test", "custom_handler": _NativeGenerateContentLLM()},
            {"provider": "genai_stream_test", "custom_handler": _StreamGenerateContentLLM()},
            {"provider": "genai_adapter_test", "custom_handler": CustomLLM()},
        ],
    )
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers])
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list])
    litellm.utils.custom_llm_setup()


@pytest.mark.asyncio
@pytest.mark.usefixtures("genai_custom_providers")
@pytest.mark.parametrize("call_type", ["agenerate_content", "agenerate_content_stream"])
@pytest.mark.parametrize("config_field", ["config", "generationConfig", "generation_config"])
@pytest.mark.parametrize("candidate_count_field", ["candidateCount", "candidate_count"])
@pytest.mark.parametrize("with_image", [False, True], ids=["text", "image"])
@pytest.mark.parametrize(
    ("deployments", "returned_candidates"),
    [
        pytest.param(("anthropic/claude-haiku-5-5",), 1, id="anthropic"),
        pytest.param(("vertex_ai/claude-haiku-5-5",), 1, id="vertex-claude"),
        pytest.param(("openai/gpt-5.5",), 1, id="openai"),
        pytest.param(("genai_adapter_test/model",), 1, id="custom-adapter"),
        pytest.param(("gemini/gemini-3.8-flash",), 3, id="gemini"),
        pytest.param(("vertex_ai/gemini-3.8-flash",), 3, id="vertex-gemini"),
        pytest.param(("genai_native_test/model",), 3, id="custom-native"),
        pytest.param(("genai_stream_test/model",), 3, id="custom-stream-only"),
        pytest.param(("anthropic/claude-haiku-5-5", "vertex_ai/gemini-3.8-flash"), 3, id="mixed"),
    ],
)
async def test_generate_content_reserves_only_the_candidates_its_deployments_return(
    call_type: str,
    config_field: str,
    candidate_count_field: str,
    with_image: bool,
    deployments: tuple[str, ...],
    returned_candidates: int,
) -> None:
    router: Final = Router(
        model_list=[{"model_name": "genai-group", "litellm_params": {"model": model}} for model in deployments]
    )
    cache: Final = DualCache()
    handler: Final = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache),
        returned_outputs_resolver=partial(resolve_returned_outputs, router),
    )
    image_parts: Final = (
        [{"inline_data": {"mime_type": "image/png", "data": _quota_media_payload("image", compressed=True)}}]
        if with_image
        else []
    )
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}, *image_parts]}]
    input_tokens, _ = estimate_input_and_output_tokens(
        handler, {"model": "genai-group", "contents": contents}, call_type
    )
    data: Final = {
        "model": "genai-group",
        "contents": contents,
        config_field: {"maxOutputTokens": 50, candidate_count_field: 3},
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-genai-candidates"), tpm_limit=1_000_000),
        cache=cache,
        data=data,
        call_type=call_type,
    )

    stash: Final = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens == input_tokens + 50 * returned_candidates
    assert data[config_field] == {"maxOutputTokens": 50, candidate_count_field: 3}


@pytest.mark.parametrize(
    "model", ["anthropic/claude-haiku-5-5", "vertex_ai/gemini-3.8-flash", "an-alias-no-router-knows"]
)
def test_a_model_no_deployment_lists_keeps_every_candidate(model: str) -> None:
    router: Final = Router(model_list=[{"model_name": "other-group", "litellm_params": {"model": "openai/gpt-5.5"}}])

    assert resolve_returned_outputs(router, model, {"model": model}, None, "candidates") is True
    assert resolve_returned_outputs(None, model, {"model": model}, None, "candidates") is True
    assert group_returns_every_output(None, model, None, "candidates") is True


_CLAUDE: Final = {"litellm_params": {"model": "anthropic/claude-haiku-5-5"}}
_GEMINI: Final = {"litellm_params": {"model": "vertex_ai/gemini-3.8-flash"}}


async def _reserved_output_candidates(router: Router, model: str, request: Mapping[str, object]) -> int:
    cache: Final = DualCache()
    handler: Final = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache),
        returned_outputs_resolver=partial(resolve_returned_outputs, router),
    )
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}]}]
    input_tokens, _ = estimate_input_and_output_tokens(
        handler, {"model": model, "contents": contents}, "agenerate_content"
    )
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-genai-fallbacks"), tpm_limit=1_000_000),
        cache=cache,
        data={"model": model, "contents": contents, "config": {"maxOutputTokens": 50, "candidateCount": 3}, **request},
        call_type="agenerate_content",
    )
    stash: Final = get_request_stash()
    assert stash is not None
    return (stash.reserved_tokens - input_tokens) // 50


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "request_fields", "returned_candidates"),
    [
        pytest.param({}, {}, 1, id="no-fallbacks"),
        pytest.param({"fallbacks": [{"claude-genai": ["gemini-genai"]}]}, {}, 3, id="router-fallbacks"),
        pytest.param({"default_fallbacks": ["gemini-genai"]}, {}, 3, id="default-fallbacks"),
        pytest.param({"context_window_fallbacks": [{"claude-genai": ["gemini-genai"]}]}, {}, 3, id="context-window"),
        pytest.param({"content_policy_fallbacks": [{"claude-genai": ["gemini-genai"]}]}, {}, 3, id="content-policy"),
        pytest.param(
            {"fallbacks": [{"claude-genai": ["claude-backup"]}, {"claude-backup": ["gemini-genai"]}]},
            {},
            3,
            id="fallback-of-a-fallback",
        ),
        pytest.param({"fallbacks": [{"claude-genai": ["claude-backup"]}]}, {}, 1, id="claude-fallback"),
        pytest.param({}, {"fallbacks": ["gemini-genai"]}, 3, id="request-model-list"),
        pytest.param({}, {"fallbacks": [{"model": "gemini-genai"}]}, 3, id="request-model-entries"),
        pytest.param({}, {"fallbacks": [{"claude-genai": ["gemini-genai"]}]}, 3, id="request-fallbacks"),
        pytest.param(
            {}, {"router_settings_override": {"fallbacks": [{"claude-genai": ["gemini-genai"]}]}}, 3, id="key-settings"
        ),
        pytest.param(
            {"fallbacks": [{"claude-genai": ["gemini-genai"]}]}, {"disable_fallbacks": True}, 1, id="fallbacks-disabled"
        ),
        pytest.param(
            {"fallbacks": [{"claude-genai": ["gemini-genai"]}]},
            {"metadata": {"_disable_fallbacks": True}},
            3,
            id="metadata-opt-out-the-router-ignores",
        ),
        pytest.param(
            {"fallbacks": [{"claude-genai": ["gemini-genai"]}]},
            {"litellm_metadata": {"_disable_fallbacks": True}},
            3,
            id="litellm-metadata-opt-out-the-router-ignores",
        ),
    ],
)
async def test_generate_content_reserves_every_candidate_a_fallback_can_return(
    router_settings: Mapping[str, object], request_fields: Mapping[str, object], returned_candidates: int
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "claude-genai", **_CLAUDE},
            {"model_name": "claude-backup", **_CLAUDE},
            {"model_name": "gemini-genai", **_GEMINI},
        ],
        **router_settings,
    )

    assert await _reserved_output_candidates(router, "claude-genai", request_fields) == returned_candidates


_OPENAI: Final = {"litellm_params": {"model": "openai/gpt-5.5", "api_key": "k"}}
_MISTRAL: Final = {"litellm_params": {"model": "mistral/mistral-large-latest", "api_key": "k"}}
_BARE_CLAUDE: Final = {"litellm_params": {"model": "claude-haiku-5-5", "api_key": "k"}}
_HOST_THAT_RETURNS_N: Final = "https://api.together.xyz/v1"
_DEEPLY_NESTED_FALLBACKS: Final = reduce(lambda nested, _: [nested], range(1000), "openai-backup")


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["acompletion", "atext_completion"])
@pytest.mark.parametrize(
    ("deployments", "router_settings", "request_fields", "returned_choices"),
    [
        pytest.param((_CLAUDE,), {}, {}, 1, id="anthropic"),
        pytest.param(
            ({"litellm_params": {"model": "bedrock/anthropic.claude-haiku-5-5"}},), {}, {}, 1, id="bedrock-claude"
        ),
        pytest.param((_OPENAI,), {}, {}, 3, id="openai"),
        pytest.param((_GEMINI,), {}, {}, 3, id="vertex-gemini"),
        pytest.param((_CLAUDE, _OPENAI), {}, {}, 3, id="mixed"),
        pytest.param((_CLAUDE,), {"fallbacks": [{"chat-group": ["openai-backup"]}]}, {}, 3, id="openai-fallback"),
        pytest.param((_MISTRAL,), {}, {}, 1, id="mistral"),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "allowed_openai_params": ["n"]}},),
            {},
            {},
            3,
            id="mistral-deployment-allows-n",
        ),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "allowed_openai_params": ["n"]}}, _MISTRAL),
            {},
            {},
            3,
            id="mistral-group-where-one-deployment-allows-n",
        ),
        pytest.param((_MISTRAL,), {}, {"allowed_openai_params": ["n"]}, 3, id="mistral-request-allows-n"),
        pytest.param(
            (_MISTRAL,),
            {"default_litellm_params": {"allowed_openai_params": ["n"]}},
            {},
            3,
            id="mistral-router-defaults-allow-n",
        ),
        pytest.param((_CLAUDE,), {}, {"allowed_openai_params": "n"}, 3, id="request-allows-n-as-string"),
        pytest.param((_MISTRAL,), {}, {"extra_body": {"n": 3}}, 3, id="mistral-request-extra-body-n"),
        pytest.param((_MISTRAL,), {}, {"extra_body": {"seed": 7}}, 1, id="mistral-request-extra-body-without-n"),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "extra_body": {"n": 3}}},),
            {},
            {},
            3,
            id="mistral-deployment-extra-body-n",
        ),
        pytest.param(
            (_MISTRAL,),
            {"default_litellm_params": {"extra_body": {"n": 3}}},
            {},
            3,
            id="mistral-router-defaults-extra-body-n",
        ),
        pytest.param((_MISTRAL,), {}, {"custom_llm_provider": "openai"}, 3, id="request-sets-the-provider"),
        pytest.param(
            (_MISTRAL,),
            {"default_litellm_params": {"custom_llm_provider": "openai"}},
            {},
            3,
            id="router-defaults-set-the-provider",
        ),
        pytest.param(
            (_MISTRAL,),
            {},
            {"user_config": {"model_list": [{"model_name": "chat-group", **_OPENAI}]}},
            3,
            id="request-brings-its-own-router",
        ),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "fallbacks": [{"model": "openai/gpt-5.5"}]}},),
            {},
            {},
            3,
            id="deployment-falls-back-on-its-own",
        ),
        pytest.param(
            (_MISTRAL,),
            {},
            {"fallbacks": [{"model": "chat-group", "allowed_openai_params": ["n"]}]},
            3,
            id="request-fallback-with-its-own-params",
        ),
        pytest.param(
            (_MISTRAL,),
            {"fallbacks": [{"chat-group": [{"model": "chat-group", "allowed_openai_params": ["n"]}]}]},
            {},
            3,
            id="router-fallback-with-its-own-params",
        ),
        pytest.param(
            (_MISTRAL,), {}, {"fallbacks": [{"model": "chat-group"}]}, 1, id="request-fallback-without-params"
        ),
        pytest.param(
            (_MISTRAL,), {}, {"fallbacks": [{"chat-group": ["chat-group"]}]}, 1, id="request-keyed-fallback-list"
        ),
        pytest.param(
            (_MISTRAL,),
            {},
            {"fallbacks": [{"chat-group": "chat-group"}]},
            3,
            id="request-keyed-fallback-the-router-walks-letter-by-letter",
        ),
        pytest.param(
            (_MISTRAL,), {}, {"fallbacks": [{"mock_response": "hi"}]}, 3, id="request-fallback-params-without-a-model"
        ),
        pytest.param(
            (_MISTRAL,),
            {},
            {"fallbacks": [{"allowed_openai_params": ["n"]}, {"model": "chat-group"}]},
            3,
            id="request-fallback-targets-with-a-list-param-and-no-model",
        ),
        pytest.param(
            (_MISTRAL,), {}, {"api_base": "https://api.deepseek.com/v1"}, 3, id="request-sets-its-own-api-base"
        ),
        pytest.param(
            (_MISTRAL,), {}, {"base_url": "https://api.deepseek.com/v1"}, 3, id="request-sets-its-own-base-url"
        ),
        pytest.param((_MISTRAL,), {}, {"deployment_id": "chat-deployment"}, 3, id="request-names-an-azure-deployment"),
        pytest.param((_MISTRAL,), {}, {"azure": True}, 3, id="request-asks-for-azure"),
        pytest.param(
            (_MISTRAL,), {}, {"litellm_credential_name": "openai-credential"}, 3, id="request-names-a-credential"
        ),
        pytest.param((_MISTRAL,), {}, {"mock_response": "hi"}, 3, id="request-mocks-the-response"),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "deployment_id": "chat-deployment"}},),
            {},
            {},
            3,
            id="deployment-names-an-azure-deployment",
        ),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "mock_response": "hi"}},),
            {},
            {},
            3,
            id="deployment-mocks-the-response",
        ),
        pytest.param(
            (_MISTRAL, {"litellm_params": {**_MISTRAL["litellm_params"], "mock_response": "hi"}}),
            {},
            {},
            3,
            id="a-mocked-deployment-beside-a-real-one",
        ),
        pytest.param(
            (_MISTRAL,),
            {},
            {"fallbacks": [{"chat-group": [{"deployment_id": "chat-deployment"}]}]},
            3,
            id="request-fallback-target-names-a-deployment",
        ),
        pytest.param(
            (_MISTRAL,),
            {"fallbacks": [{"chat-group": [{"mock_response": "hi"}]}]},
            {},
            3,
            id="router-fallback-target-mocks-the-response",
        ),
        pytest.param((_MISTRAL,), {}, {"specific_deployment": True}, 3, id="request-asks-for-a-specific-deployment"),
        pytest.param((_MISTRAL,), {}, {"fallbacks": _DEEPLY_NESTED_FALLBACKS}, 3, id="request-nests-its-fallbacks"),
        pytest.param(
            ({"litellm_params": {**_MISTRAL["litellm_params"], "silent_model": "openai-backup"}},),
            {},
            {},
            3,
            id="deployment-mirrors-to-a-silent-model",
        ),
        pytest.param((_BARE_CLAUDE,), {}, {}, 1, id="bare-claude-name"),
        pytest.param(
            ({"litellm_params": {**_BARE_CLAUDE["litellm_params"], "base_url": _HOST_THAT_RETURNS_N}},),
            {},
            {},
            3,
            id="deployment-base-url-names-a-host-that-returns-n",
        ),
        pytest.param(
            (_BARE_CLAUDE,),
            {"default_litellm_params": {"api_base": _HOST_THAT_RETURNS_N}},
            {},
            3,
            id="router-defaults-name-a-host-that-returns-n",
        ),
    ],
)
async def test_chat_n_reserves_only_the_choices_its_deployments_return(
    call_type: str,
    deployments: tuple[Mapping[str, object], ...],
    router_settings: Mapping[str, object],
    request_fields: Mapping[str, object],
    returned_choices: int,
) -> None:
    router: Final = Router(
        model_list=[
            *({"model_name": "chat-group", **deployment} for deployment in deployments),
            {"model_name": "openai-backup", **_OPENAI},
        ],
        **router_settings,
    )
    cache: Final = DualCache()
    handler: Final = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache),
        returned_outputs_resolver=partial(resolve_returned_outputs, router),
    )
    prompt: Final = (
        {"messages": [{"role": "user", "content": "Hello"}]} if call_type == "acompletion" else {"prompt": "Hello"}
    )
    input_tokens, _ = estimate_input_and_output_tokens(handler, {"model": "chat-group", **prompt}, call_type)
    data: Final = {"model": "chat-group", **prompt, **request_fields, "max_tokens": 50, "n": 3}

    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-chat-choices"), tpm_limit=1_000_000),
        cache=cache,
        data=data,
        call_type=call_type,
    )

    stash: Final = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens == input_tokens + 50 * returned_choices
    assert data["n"] == 3


_ANTHROPIC_CATCH_ALL: Final = {"model_name": "*", "litellm_params": {"model": "anthropic/*"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("catch_all", [(), (_ANTHROPIC_CATCH_ALL,)], ids=["no-catch-all", "anthropic-catch-all"])
@pytest.mark.parametrize(
    ("deployment_id", "returned_candidates"), [("claude-deployment", 1), ("gemini-deployment", 3)]
)
async def test_generate_content_naming_a_deployment_reserves_the_candidates_that_deployment_returns(
    catch_all: tuple[Mapping[str, object], ...], deployment_id: str, returned_candidates: int
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "mixed-genai", **_CLAUDE, "model_info": {"id": "claude-deployment"}},
            {"model_name": "mixed-genai", **_GEMINI, "model_info": {"id": "gemini-deployment"}},
            *catch_all,
        ]
    )

    assert await _reserved_output_candidates(router, deployment_id, {}) == returned_candidates


_OPENAI_CREDENTIAL: Final = CredentialItem(
    credential_name="openai-credential", credential_values={"custom_llm_provider": "openai"}, credential_info={}
)
_UNREADABLE_CREDENTIAL: Final = CredentialItem(
    credential_name="unreadable-credential", credential_values={"api_base": 123}, credential_info={}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "model_alias_map", "credentials", "returned_candidates"),
    [
        pytest.param(_CLAUDE["litellm_params"], {}, [], 1, id="plain-claude"),
        pytest.param(
            {**_GEMINI["litellm_params"], "litellm_credential_name": "openai-credential"},
            {},
            [_OPENAI_CREDENTIAL],
            3,
            id="vertex-with-a-credential-naming-openai",
        ),
        pytest.param(
            _GEMINI["litellm_params"],
            {"vertex_ai/gemini-3.8-flash": "anthropic/claude-haiku-5-5"},
            [],
            3,
            id="model-alias-map-sends-vertex-to-claude",
        ),
        pytest.param(
            {**_CLAUDE["litellm_params"], "litellm_credential_name": "unreadable-credential"},
            {},
            [_UNREADABLE_CREDENTIAL],
            3,
            id="claude-with-a-credential-the-check-cannot-read",
        ),
    ],
)
async def test_generate_content_keeps_every_candidate_a_deployment_returns_as_listed(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, object],
    model_alias_map: Mapping[str, str],
    credentials: Sequence[CredentialItem],
    returned_candidates: int,
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", dict(model_alias_map))
    monkeypatch.setattr(litellm, "credential_list", list(credentials))
    router: Final = Router(model_list=[{"model_name": "genai-group", "litellm_params": dict(deployment_params)}])

    assert await _reserved_output_candidates(router, "genai-group", {}) == returned_candidates


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gemini_deployment_id", "returned_candidates"),
    [
        pytest.param("shared-name", 3, id="alias-is-also-a-gemini-deployment-id"),
        pytest.param("gemini-deployment", 1, id="alias-only"),
    ],
)
async def test_generate_content_judges_a_deployment_id_an_alias_also_names(
    gemini_deployment_id: str, returned_candidates: int
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "claude-genai", **_CLAUDE},
            {"model_name": "gemini-genai", **_GEMINI, "model_info": {"id": gemini_deployment_id}},
        ],
        model_group_alias={"shared-name": "claude-genai"},
    )

    assert await _reserved_output_candidates(router, "shared-name", {}) == returned_candidates


@pytest.mark.asyncio
async def test_generate_content_keeps_every_candidate_for_a_strategy_router_group() -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "gemini-genai", **_GEMINI},
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {
                        "classifier_type": "heuristic",
                        "adaptive": False,
                        "tiers": {tier: "gemini-genai" for tier in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")},
                    },
                    "complexity_router_default_model": "gemini-genai",
                },
            },
        ]
    )

    assert (
        await _reserved_output_candidates(router, "smart-router", {"messages": [{"role": "user", "content": "Hello"}]})
        == 3
    )


_TEAM_FAST: Final = {
    "model_name": "team-fast-deployment",
    **_OPENAI,
    "model_info": {"team_id": "team-1", "team_public_model_name": "team-fast"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_role", "team_id", "returned_choices"),
    [
        pytest.param("proxy_admin", None, 3, id="admin-without-a-team"),
        pytest.param("internal_user", None, 1, id="user-without-a-team-gets-the-catch-all"),
        pytest.param("internal_user", "team-1", 3, id="member-of-the-team"),
    ],
)
async def test_chat_n_reserves_the_choices_of_a_team_model_an_admin_without_a_team_names(
    user_role: str, team_id: str | None, returned_choices: int
) -> None:
    router: Final = Router(model_list=[_TEAM_FAST, _ANTHROPIC_CATCH_ALL])
    caller: Final = UserAPIKeyAuth(user_role=user_role, team_id=team_id)

    assert (
        await _reserved_chat_choices(router, "team-fast", {"metadata": {"user_api_key_auth": caller}}, team_id)
        == returned_choices
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["anthropic/claude-broken", "anthropic/anthropic/claude-broken"])
@pytest.mark.parametrize(
    ("fallbacks", "returned_choices"),
    [pytest.param([{"claude-broken": ["openai-backup"]}], 3, id="bare-fallback-key"), pytest.param([], 1, id="none")],
)
async def test_chat_n_follows_a_bare_fallback_key_past_every_provider_prefix(
    model: str, fallbacks: list[object], returned_choices: int
) -> None:
    router: Final = Router(
        model_list=[_ANTHROPIC_CATCH_ALL, {"model_name": "openai-backup", **_OPENAI}], fallbacks=fallbacks
    )

    assert await _reserved_chat_choices(router, model) == returned_choices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fallbacks",
    [
        pytest.param([f"anthropic/catch-all-only-{index}" for index in range(4800)], id="thousands-of-names"),
        pytest.param(
            [
                {"claude": ["anthropic/chain-0"]},
                *({f"anthropic/chain-{index}": [f"anthropic/chain-{index + 1}"]} for index in range(2400)),
            ],
            id="a-long-chain-of-keyed-entries",
        ),
    ],
)
async def test_chat_n_keeps_every_choice_quickly_for_more_fallback_groups_than_it_judges(
    fallbacks: list[object],
) -> None:
    router: Final = Router(model_list=[_ANTHROPIC_CATCH_ALL])
    started: Final = time.perf_counter()

    assert await _reserved_chat_choices(router, "claude", {"fallbacks": fallbacks}) == 3
    assert time.perf_counter() - started < 2


async def _reserved_chat_choices(
    router: Router,
    model: str,
    request_fields: Mapping[str, object] = MappingProxyType({}),
    team_id: str | None = None,
) -> int:
    cache: Final = DualCache()
    handler: Final = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache),
        returned_outputs_resolver=partial(resolve_returned_outputs, router),
    )
    messages: Final = [{"role": "user", "content": "Hello"}]
    input_tokens, _ = estimate_input_and_output_tokens(handler, {"model": model, "messages": messages}, "acompletion")
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-chat-routes"), tpm_limit=1_000_000, team_id=team_id),
        cache=cache,
        data={"model": model, "messages": messages, **request_fields, "max_tokens": 50, "n": 3},
        call_type="acompletion",
    )
    stash: Final = get_request_stash()
    assert stash is not None
    return (stash.reserved_tokens - input_tokens) // 50


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catch_all", "model", "returned_choices"),
    [
        pytest.param((), "openai-deployment", 3, id="openai-deployment-id"),
        pytest.param((), "claude-deployment", 1, id="claude-deployment-id"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "openai-deployment", 3, id="openai-deployment-id-beside-catch-all"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "claude-deployment", 1, id="claude-deployment-id-beside-catch-all"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "openai-group", 3, id="openai-group-beside-catch-all"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "gpt-unlisted", 1, id="name-only-the-catch-all-serves"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "claude-group,openai-group", 3, id="comma-list-claude-first"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "openai-group, claude-group", 3, id="comma-list-openai-first"),
        pytest.param((_ANTHROPIC_CATCH_ALL,), "claude-group,claude-backup", 3, id="comma-list-of-claude-groups"),
        pytest.param((), "claude-group,openai-deployment", 3, id="comma-list-naming-a-deployment"),
    ],
)
async def test_chat_n_reserves_the_choices_of_a_named_deployment_and_every_choice_for_a_comma_list(
    catch_all: tuple[Mapping[str, object], ...], model: str, returned_choices: int
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "claude-group", **_CLAUDE, "model_info": {"id": "claude-deployment"}},
            {"model_name": "claude-backup", **_CLAUDE},
            {"model_name": "openai-group", **_OPENAI, "model_info": {"id": "openai-deployment"}},
            *catch_all,
        ]
    )

    assert await _reserved_chat_choices(router, model) == returned_choices


@pytest.mark.parametrize("model", ["github_copilot/gpt-sol-latest", "chatgpt/gpt-6.3-astra"])
@pytest.mark.parametrize(("outputs", "returns_every_output"), [("choices", True), ("candidates", False)])
def test_a_signed_in_provider_group_is_judged_without_its_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str, outputs: RequestedOutputs, returns_every_output: bool
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    router: Final = Router(model_list=[{"model_name": "signed-in-group", "litellm_params": {"model": model}}])

    assert resolve_returned_outputs(router, "signed-in-group", {}, None, outputs) is returns_every_output


_UNKNOWN_SCALEDOWN: Final = {"litellm_params": {"model": "scaledown/typo", "api_key": "k"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary", "fallback"),
    [
        pytest.param(_CLAUDE, _UNKNOWN_SCALEDOWN, id="fallback-lookup-fails"),
        pytest.param(_UNKNOWN_SCALEDOWN, _CLAUDE, id="group-lookup-fails"),
    ],
)
async def test_chat_n_keeps_every_choice_when_a_route_lookup_fails(
    primary: Mapping[str, object], fallback: Mapping[str, object]
) -> None:
    router: Final = Router(
        model_list=[{"model_name": "primary-group", **primary}, {"model_name": "fallback-group", **fallback}],
        fallbacks=[{"primary-group": ["fallback-group"]}],
    )

    assert await _reserved_chat_choices(router, "primary-group") == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_list", "router_settings", "model"),
    [
        pytest.param(
            [
                {
                    "model_name": "mistral-group",
                    "litellm_params": {**_MISTRAL["litellm_params"], "allowed_openai_params": ["n"]},
                }
            ],
            {},
            "mistral/mistral-large-latest",
            id="upstream-model-name",
        ),
        pytest.param(
            [
                {
                    "model_name": "team-openai",
                    **_OPENAI,
                    "model_info": {
                        "id": "team-openai-id",
                        "team_id": "team-1",
                        "team_public_model_name": "mistral/mistral-large-latest",
                    },
                }
            ],
            {},
            "mistral/mistral-large-latest",
            id="team-public-name",
        ),
        pytest.param(
            [_ANTHROPIC_CATCH_ALL],
            {"router_general_settings": RouterGeneralSettings(pass_through_all_models=True)},
            "openai/gpt-5.5",
            id="passed-through-past-a-catch-all",
        ),
    ],
)
async def test_chat_n_keeps_every_choice_for_a_name_the_proxy_serves_outside_its_groups(
    model_list: Sequence[Mapping[str, object]], router_settings: Mapping[str, object], model: str
) -> None:
    assert await _reserved_chat_choices(Router(model_list=[*model_list], **router_settings), model) == 3


_STRICT_CLAUDE_AND_GPT: Final = (
    {"model_name": "claude-strict", **_CLAUDE},
    {"model_name": "claude-backup", **_CLAUDE},
    {"model_name": "openai-group", **_OPENAI},
)
_TEAM_CLAUDE: Final = {
    "model_name": "team-claude",
    **_CLAUDE,
    "model_info": {"id": "team-claude-id", "team_id": "team-1", "team_public_model_name": "claude-public"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_list", "router_settings", "model", "request_fields", "team_id", "returned_choices"),
    [
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {
                "fallbacks": [{"claude-strict": ["openai-group"]}],
                "model_group_alias": {"alias-strict": "claude-strict"},
            },
            "alias-strict",
            {},
            None,
            3,
            id="alias-to-a-group-that-falls-back",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {"model_group_alias": {"alias-strict": "claude-strict"}},
            "alias-strict",
            {},
            None,
            1,
            id="alias-to-a-group-without-fallbacks",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {
                "fallbacks": [{"claude-strict": ["alias-backup"]}, {"claude-backup": ["openai-group"]}],
                "model_group_alias": {"alias-backup": "claude-backup"},
            },
            "claude-strict",
            {},
            None,
            3,
            id="fallback-to-an-alias-with-its-own-chain",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {},
            "claude-strict",
            {
                "router_settings_override": {
                    "fallbacks": [{"claude-strict": ["key-alias"]}],
                    "model_group_alias": {"key-alias": "openai-group"},
                }
            },
            None,
            3,
            id="fallback-to-a-key-settings-alias",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {},
            "claude-strict",
            {
                "router_settings_override": {
                    "fallbacks": [{"claude-strict": ["key-alias"]}],
                    "model_group_alias": {"key-alias": "claude-backup"},
                }
            },
            None,
            1,
            id="fallback-to-a-key-settings-alias-for-claude",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {"default_litellm_params": {"fallbacks": ["openai/gpt-5.5"]}},
            "claude-strict",
            {},
            None,
            3,
            id="router-defaults-fall-back",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {"default_litellm_params": {"prompt_id": "house-prompt"}},
            "claude-strict",
            {},
            None,
            3,
            id="router-defaults-name-a-prompt",
        ),
        pytest.param(
            ({"model_name": "claude-strict", "litellm_params": {**_CLAUDE["litellm_params"], "prompt_id": "p"}},),
            {},
            "claude-strict",
            {},
            None,
            3,
            id="deployment-names-a-prompt",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {},
            "claude-strict",
            {"prompt_id": "house-prompt"},
            None,
            3,
            id="request-names-a-prompt",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {},
            "claude-strict",
            {"litellm_session_id": "session-1"},
            None,
            3,
            id="session-a-guardrail-can-pin-elsewhere",
        ),
        pytest.param(
            _STRICT_CLAUDE_AND_GPT,
            {},
            "claude-strict",
            {"metadata": {"session_id": "session-1"}},
            None,
            3,
            id="session-in-metadata",
        ),
        pytest.param(
            (_TEAM_CLAUDE, {"model_name": "openai-group", **_OPENAI}),
            {"fallbacks": [{"team-claude": ["openai-group"]}]},
            "claude-public",
            {},
            "team-1",
            3,
            id="team-model-that-falls-back",
        ),
        pytest.param(
            (_TEAM_CLAUDE, {"model_name": "openai-group", **_OPENAI}),
            {},
            "claude-public",
            {},
            "team-1",
            1,
            id="team-model-without-fallbacks",
        ),
    ],
)
async def test_chat_n_keeps_every_choice_a_rerouted_call_can_return(
    model_list: Sequence[Mapping[str, object]],
    router_settings: Mapping[str, object],
    model: str,
    request_fields: Mapping[str, object],
    team_id: str | None,
    returned_choices: int,
) -> None:
    router: Final = Router(model_list=[*model_list], **router_settings)

    assert await _reserved_chat_choices(router, model, request_fields, team_id) == returned_choices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "model_alias_map", "credentials", "returned_choices"),
    [
        pytest.param({"model": "anthropic/claude-haiku-5-5"}, {}, [], 1, id="plain-claude"),
        pytest.param(
            {"model": "anthropic/claude-haiku-5-5"},
            {"anthropic/claude-haiku-5-5": "openai/gpt-5.5"},
            [],
            3,
            id="model-alias-map-rewrites-the-deployment",
        ),
        pytest.param(
            {"model": "claude-haiku-5-5", "litellm_credential_name": "openai-credential"},
            {},
            [
                CredentialItem(
                    credential_name="openai-credential",
                    credential_values={"custom_llm_provider": "openai"},
                    credential_info={},
                )
            ],
            3,
            id="credential-sets-the-provider",
        ),
        pytest.param(
            {"model": "anthropic/claude-haiku-5-5", "litellm_credential_name": "missing-credential"},
            {},
            [],
            3,
            id="credential-the-sdk-cannot-load",
        ),
    ],
)
async def test_chat_n_judges_each_deployment_as_the_sdk_will_call_it(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, object],
    model_alias_map: Mapping[str, str],
    credentials: Sequence[CredentialItem],
    returned_choices: int,
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", dict(model_alias_map))
    monkeypatch.setattr(litellm, "credential_list", list(credentials))
    router: Final = Router(model_list=[{"model_name": "claude-group", "litellm_params": dict(deployment_params)}])

    assert await _reserved_chat_choices(router, "claude-group") == returned_choices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail_settings", "returned_choices"),
    [
        pytest.param(
            {"on_sensitive_data": "route", "sensitive_data_route_to_model": "openai-group"}, 3, id="to-openai"
        ),
        pytest.param(
            {"on_sensitive_data": "route", "sensitive_data_route_to_model": "claude-backup"}, 1, id="to-claude"
        ),
        pytest.param({}, 1, id="no-reroute"),
    ],
)
async def test_chat_n_reserves_the_choices_a_sensitive_data_reroute_can_return(
    monkeypatch: pytest.MonkeyPatch, guardrail_settings: Mapping[str, str], returned_choices: int
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "claude-group", **_CLAUDE},
            {"model_name": "claude-backup", **_CLAUDE},
            {"model_name": "openai-group", **_OPENAI},
        ]
    )
    monkeypatch.setattr(litellm, "callbacks", [CustomGuardrail(guardrail_name="sensitive-route", **guardrail_settings)])

    assert await _reserved_chat_choices(router, "claude-group") == returned_choices


@pytest.mark.usefixtures("genai_custom_providers")
def test_a_custom_handler_swapped_while_running_is_judged_again(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = Router(
        model_list=[{"model_name": "swap-group", "litellm_params": {"model": "genai_adapter_test/model"}}]
    )

    assert resolve_returned_outputs(router, "swap-group", {}, None, "candidates") is False
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "genai_adapter_test", "custom_handler": _NativeGenerateContentLLM()}],
    )
    assert resolve_returned_outputs(router, "swap-group", {}, None, "candidates") is True


def test_a_cost_map_change_is_judged_again() -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "opencode-group", "litellm_params": {"model": "opencode/cost-map-probe", "api_key": "k"}}
        ]
    )

    assert resolve_returned_outputs(router, "opencode-group", {}, None, "candidates") is False
    litellm.register_model(
        {
            "opencode/cost-map-probe": {
                "litellm_provider": "opencode",
                "mode": "chat",
                "supported_endpoints": ["/v1beta/models"],
            }
        }
    )
    assert resolve_returned_outputs(router, "opencode-group", {}, None, "candidates") is True


class _PreCallModelSwap(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "model": "openai-group"}


class _DeploymentModelSwap(CustomLogger):
    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> dict[str, object]:
        return {**kwargs, "model": "openai/gpt-5.5"}


class _PreRoutingModelSwap(CustomLogger):
    async def async_pre_routing_hook(
        self,
        model: str,
        request_kwargs: dict[str, object],
        messages: list[dict[str, object]] | None = None,
        input: object = None,
        specific_deployment: bool | None = False,
    ) -> PreRoutingHookResponse:
        return PreRoutingHookResponse(model="openai-group", messages=messages)


class _V2ModelSwap(CustomLoggerV2):
    @on(Hook.pre_call, reads={Field.model}, writes={Field.model})
    async def pre_call(self, view: object, ctx: CallContext[object]) -> Patch:
        return Patch().set(Field.model, "openai-group")


class _V2Observer(CustomLoggerV2):
    @on(Hook.pre_call, reads={Field.model})
    async def pre_call(self, view: object, ctx: CallContext[object]) -> None:
        return None


class _SpendLogger(CustomLogger):
    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        return None


class _GuardrailWithoutItsOwnHooks(CustomGuardrail):
    pass


class _GuardrailModelSwap(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        request_data["model"] = "openai-group"  # rebind-ok: a guardrail moves the call by writing the model it is handed
        return inputs


class _AgenticLoopModelSwap(CustomLogger):
    async def async_build_chat_completion_agentic_loop_plan(
        self,
        tools: dict[str, object],
        model: str,
        messages: list[dict[str, object]],
        response: object,
        optional_params: dict[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: dict[str, object],
    ) -> AgenticLoopPlan:
        return AgenticLoopPlan(run_agentic_loop=True, request_patch=AgenticLoopRequestPatch(model="openai-group"))


class _PromptManagerModelSwap(CustomPromptManagement):
    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict,
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return "openai-group", messages, non_default_params



class _SubclassedPromptManager(GenericPromptManager):
    def __init__(self) -> None:
        super().__init__(api_base="http://prompts.invalid")

    def should_run_prompt_management(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> bool:
        return True


def _shipped_prompt_manager_with_a_helper_on_the_object() -> GenericPromptManager:
    manager: Final = GenericPromptManager(api_base="http://prompts.invalid")
    manager.should_run_prompt_management = lambda *args, **kwargs: True  # pyright: ignore[reportAttributeAccessIssue]  # the admin's code sets the helper on the object
    return manager


def _logger_with_a_deployment_hook_on_the_object() -> CustomLogger:
    logger: Final = _SpendLogger()
    logger.async_pre_call_deployment_hook = _DeploymentModelSwap().async_pre_call_deployment_hook  # pyright: ignore[reportAttributeAccessIssue]  # the admin's code sets the hook on the object
    return logger

@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_callback", "returned_choices"),
    [
        pytest.param(_PreCallModelSwap, 3, id="pre-call-hook"),
        pytest.param(_DeploymentModelSwap, 3, id="deployment-hook"),
        pytest.param(_PreRoutingModelSwap, 3, id="pre-routing-hook"),
        pytest.param(_V2ModelSwap, 3, id="v2-pre-call"),
        pytest.param(partial(_GuardrailModelSwap, guardrail_name="model-swap"), 3, id="guardrail-apply"),
        pytest.param(_AgenticLoopModelSwap, 3, id="agentic-loop-plan"),
        pytest.param(_SubclassedPromptManager, 3, id="subclass-of-a-shipped-prompt-manager"),
        pytest.param(_logger_with_a_deployment_hook_on_the_object, 3, id="hook-set-on-the-object"),
        pytest.param(
            _shipped_prompt_manager_with_a_helper_on_the_object, 3, id="prompt-manager-helper-set-on-a-shipped-object"
        ),
        pytest.param(partial(GenericPromptManager, api_base="http://prompts.invalid"), 1, id="shipped-prompt-manager"),
        pytest.param(_V2Observer, 1, id="v2-read-only"),
        pytest.param(_SpendLogger, 1, id="logging-only"),
        pytest.param(partial(_GuardrailWithoutItsOwnHooks, guardrail_name="custom-check"), 1, id="shipped-hooks-only"),
    ],
)
async def test_chat_n_reserves_every_choice_when_a_custom_hook_can_change_the_model(
    monkeypatch: pytest.MonkeyPatch, make_callback: Callable[[], object], returned_choices: int
) -> None:
    router: Final = Router(
        model_list=[{"model_name": "claude-group", **_CLAUDE}, {"model_name": "openai-group", **_OPENAI}]
    )
    monkeypatch.setattr(litellm, "callbacks", [make_callback()])

    assert await _reserved_chat_choices(router, "claude-group") == returned_choices



class _PicksTheOpenAIDeployment(CustomRoutingStrategyBase):
    def __init__(self, router: Router) -> None:
        self._router = router

    async def async_get_available_deployment(
        self,
        model: str,
        messages: list[dict[str, str]] | None = None,
        input: str | list[object] | None = None,
        specific_deployment: bool | None = False,
        request_kwargs: dict[str, object] | None = None,
    ) -> object:
        return self._router.registry().deployments("openai-group")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(("custom_strategy", "returned_choices"), [(True, 3), (False, 1)])
async def test_chat_n_reserves_every_choice_when_a_custom_routing_strategy_picks_the_deployment(
    monkeypatch: pytest.MonkeyPatch, custom_strategy: bool, returned_choices: int
) -> None:
    router: Final = Router(
        model_list=[{"model_name": "claude-group", **_CLAUDE}, {"model_name": "openai-group", **_OPENAI}]
    )
    monkeypatch.setattr(litellm, "callbacks", [])
    if custom_strategy:
        router.register_plugin(_PicksTheOpenAIDeployment(router))

    assert await _reserved_chat_choices(router, "claude-group") == returned_choices

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback_list", ["success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"]
)
async def test_chat_n_reserves_every_choice_when_a_prompt_manager_sits_in_another_callback_list(
    monkeypatch: pytest.MonkeyPatch, callback_list: str
) -> None:
    router: Final = Router(
        model_list=[{"model_name": "claude-group", **_CLAUDE}, {"model_name": "openai-group", **_OPENAI}]
    )
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, callback_list, [_PromptManagerModelSwap()])

    assert await _reserved_chat_choices(router, "claude-group") == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type",
    ["agenerate_content", "agenerate_content_stream"],
)
@pytest.mark.parametrize("config_field", [None, "config", "generationConfig", "generation_config"])
async def test_project_otpm_injects_google_genai_native_output_cap(
    rate_limiter,
    call_type,
    config_field,
):
    handler, cache = rate_limiter
    model = "gemini/gemini-3-flash-preview"
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-google-genai-native-implicit-otpm"),
        project_id="project-google-genai-native-implicit-otpm",
        project_metadata={"model_otpm_limit": {model: 40}},
    )
    data = {
        "model": model,
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
    }
    if config_field is not None:
        data[config_field] = {"temperature": 0}

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type=call_type,
    )

    stash = get_request_stash()
    assert stash is not None
    assert stash.otpm_reserved_tokens == 10
    expected_config_field = config_field or "config"
    assert data[expected_config_field]["maxOutputTokens"] == 10
    assert [field for field in ("config", "generationConfig", "generation_config") if field in data] == [
        expected_config_field
    ]
    assert "max_tokens" not in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configs",
    [
        {"config": {}, "generationConfig": {"maxOutputTokens": 100}},
        {"generationConfig": {"maxOutputTokens": 100}, "generation_config": {"max_output_tokens": 10}},
        {"config": {"maxOutputTokens": 100}, "generationConfig": {"maxOutputTokens": 10}},
    ],
)
async def test_project_otpm_checks_the_first_non_empty_google_genai_config(rate_limiter, configs):
    handler, cache = rate_limiter
    model = "gemini/gemini-3-flash-preview"
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-google-genai-config-precedence"),
        project_id="project-google-genai-config-precedence",
        project_metadata={"model_otpm_limit": {model: 50}},
    )

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data={"model": model, "contents": [{"role": "user", "parts": [{"text": "Hello"}]}], **configs},
            call_type="agenerate_content",
        )

    assert getattr(exc_info.value, "status_code", None) == 429


@pytest.mark.asyncio
async def test_project_otpm_injects_cap_into_the_first_non_empty_google_genai_config(rate_limiter):
    handler, cache = rate_limiter
    model = "gemini/gemini-3-flash-preview"
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-google-genai-config-inject-precedence"),
        project_id="project-google-genai-config-inject-precedence",
        project_metadata={"model_otpm_limit": {model: 40}},
    )
    data: Final = {
        "model": model,
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "config": {},
        "generationConfig": {"temperature": 0},
        "generation_config": {"max_output_tokens": 5000},
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="agenerate_content",
    )

    assert data["generationConfig"] == {"temperature": 0, "maxOutputTokens": 10}
    assert data["config"] == {}


@pytest.mark.asyncio
async def test_project_otpm_over_limit_rolls_back_itpm_reservation(rate_limiter):
    """
    When ITPM reserves fine but OTPM is then over limit, the ITPM
    reservation this same pre-call already made must be rolled back --
    otherwise it leaks until the window's TTL, silently shrinking the ITPM
    budget for every other request in that minute.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-otpm-rollback"),
        project_id="proj-mantle-rollback",
        project_metadata={
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 1000000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 10},
        },
    )

    itpm_counter = RateLimitScope("model_per_project_itpm", "proj-mantle-rollback:bedrock_mantle/claude-opus").counter(
        "tokens"
    )

    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 500,  # blows past the 10-token OTPM limit
    }

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="",
        )
    assert getattr(exc_info.value, "status_code", None) == 429

    cached_value = handler.rate_limits.local((itpm_counter,))[0]
    assert int(cached_value or 0) == 0, f"ITPM reservation leaked after OTPM rejection: counter={cached_value}"


_RECONCILED_PROJECT_AUTH: Final = UserAPIKeyAuth(
    api_key=hash_token("sk-project-reconcile"),
    project_id="project",
    project_metadata={"model_itpm_limit": {"model": 1000}},
)


async def _reserve_project_itpm(handler, cache) -> None:
    await handler.async_pre_call_hook(
        user_api_key_dict=_RECONCILED_PROJECT_AUTH,
        cache=cache,
        data={
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5,
            "litellm_call_id": "project-reconcile",
        },
        call_type="acompletion",
    )
    stash = get_request_stash()
    assert stash is not None and stash.itpm_reserved_tokens > 0


async def _log_project_success(handler, at: datetime) -> None:
    await handler.async_log_success_event(
        kwargs={
            "litellm_call_id": "project-reconcile",
            "standard_logging_object": {
                "metadata": {
                    "user_api_key_hash": _RECONCILED_PROJECT_AUTH.api_key,
                    "user_api_key_project_id": _RECONCILED_PROJECT_AUTH.project_id,
                }
            },
            "litellm_params": {"metadata": {"model_group": "model"}},
        },
        response_obj=ModelResponse(usage=Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10)),
        start_time=at,
        end_time=at,
    )


@pytest.mark.asyncio
async def test_project_reconciliation_does_not_decrement_later_window():
    current_time = datetime(2026, 8, 5, 12, 0, 0)
    cache = DualCache()
    handler = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache),
        time_provider=lambda: current_time,
    )
    handler.window_size = 60
    scope = (PROJECT_ITPM_DESCRIPTOR_KEY, "project:model")
    descriptor = {
        "key": scope[0],
        "value": scope[1],
        "rate_limit": {"tokens_per_unit": 1000, "window_size": 60},
    }
    await _reserve_project_itpm(handler, cache)
    counter = RateLimitScope(*scope).counter("tokens")

    current_time += timedelta(seconds=61)
    await atomic_check_and_increment_by_n(
        handler,
        descriptors=[descriptor],
        increments=[{"tokens": 20}],
    )

    await _log_project_success(handler, current_time)

    assert float(handler.rate_limits.local((counter,))[0] or 0) == 20


@pytest.mark.asyncio
async def test_project_reconciliation_decrements_its_active_window(rate_limiter):
    handler, cache = rate_limiter
    await _reserve_project_itpm(handler, cache)
    counter = RateLimitScope(PROJECT_ITPM_DESCRIPTOR_KEY, "project:model").counter("tokens")

    await _log_project_success(handler, datetime.now())

    assert float(handler.rate_limits.local((counter,))[0] or 0) == 10


@pytest.mark.asyncio
async def test_proxy_rejection_refunds_itpm_otpm_by_their_own_amount_not_combined(
    rate_limiter,
):
    """
    Regression for a Greptile-flagged bug: when a project configures both a
    combined model_tpm_limit and split model_itpm_limit/model_otpm_limit for
    the same model, async_post_call_failure_hook's proxy-side refund path
    used to decrement every token descriptor -- including the ITPM/OTPM
    ones -- by the flat combined reservation amount, instead of each
    bucket's own reserved amount. That drives the split counters negative
    (or under-refunds them) instead of returning them to exactly zero.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-mixed-tpm-io")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-mixed",
        project_metadata={
            "model_tpm_limit": {"bedrock_mantle/claude-opus": 100000},
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 100000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 100000},
        },
    )

    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello there, this is a test message"}],
        "max_tokens": 60,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    tpm_counter = RateLimitScope("model_per_project", "proj-mixed:bedrock_mantle/claude-opus").counter("tokens")
    itpm_counter = RateLimitScope("model_per_project_itpm", "proj-mixed:bedrock_mantle/claude-opus").counter("tokens")
    otpm_counter = RateLimitScope("model_per_project_otpm", "proj-mixed:bedrock_mantle/claude-opus").counter("tokens")

    tpm_reserved = int(handler.rate_limits.local((tpm_counter,))[0] or 0)
    itpm_reserved = int(handler.rate_limits.local((itpm_counter,))[0] or 0)
    otpm_reserved = int(handler.rate_limits.local((otpm_counter,))[0] or 0)
    assert tpm_reserved > 0 and itpm_reserved > 0 and otpm_reserved > 0

    await handler.async_post_call_failure_hook(
        request_data=data,
        original_exception=Exception("guardrail rejected"),
        user_api_key_dict=user_api_key_dict,
    )

    tpm_after = int(handler.rate_limits.local((tpm_counter,))[0] or 0)
    itpm_after = int(handler.rate_limits.local((itpm_counter,))[0] or 0)
    otpm_after = int(handler.rate_limits.local((otpm_counter,))[0] or 0)

    assert tpm_after == 0, f"combined TPM counter leaked: {tpm_after}"
    assert itpm_after == 0, f"ITPM counter corrupted by combined-amount refund: {itpm_after}"
    assert otpm_after == 0, f"OTPM counter corrupted by combined-amount refund: {otpm_after}"


@pytest.mark.asyncio
async def test_proxy_rejection_refunds_itpm_otpm_only_reservation_with_no_combined_tpm(
    rate_limiter,
):
    """
    Regression for the second half of the same bug: with only
    model_itpm_limit/model_otpm_limit configured (no model_tpm_limit), the
    combined reserved_tokens is 0, and the proxy-side refund path used to
    return immediately on that -- leaking the ITPM/OTPM reservations until
    the rate-limit window's TTL expired.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-io-only")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-io-only",
        project_metadata={
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 100000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 100000},
        },
    )

    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello there, this is a test message"}],
        "max_tokens": 60,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    itpm_counter = RateLimitScope("model_per_project_itpm", "proj-io-only:bedrock_mantle/claude-opus").counter("tokens")
    otpm_counter = RateLimitScope("model_per_project_otpm", "proj-io-only:bedrock_mantle/claude-opus").counter("tokens")
    assert int(handler.rate_limits.local((itpm_counter,))[0] or 0) > 0
    assert int(handler.rate_limits.local((otpm_counter,))[0] or 0) > 0

    await handler.async_post_call_failure_hook(
        request_data=data,
        original_exception=Exception("guardrail rejected"),
        user_api_key_dict=user_api_key_dict,
    )

    itpm_after = int(handler.rate_limits.local((itpm_counter,))[0] or 0)
    otpm_after = int(handler.rate_limits.local((otpm_counter,))[0] or 0)
    assert itpm_after == 0, f"ITPM-only reservation leaked on proxy rejection: {itpm_after}"
    assert otpm_after == 0, f"OTPM-only reservation leaked on proxy rejection: {otpm_after}"


@pytest.mark.asyncio
async def test_otpm_rejection_does_not_double_refund_combined_tpm(rate_limiter):
    """
    Regression for a High-severity review finding: when the project ITPM
    reservation succeeds but OTPM is then over limit,
    the project ITPM/OTPM reservation rolls back the combined-TPM
    reservation that already succeeded earlier in the same pre-call, then
    raises. If it doesn't also mark that reservation released,
    async_post_call_failure_hook -- which fires next in the real request
    lifecycle, since raising from async_pre_call_hook triggers it -- sees
    the same still-stashed reservation and refunds it a second time,
    driving the combined TPM counter negative and letting a caller push
    past the project's real TPM budget by repeatedly triggering OTPM
    rejections.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-double-refund")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-double-refund",
        project_metadata={
            "model_tpm_limit": {"bedrock_mantle/claude-opus": 100000},
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 100000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 5},
        },
    )

    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello there, this is a test message"}],
        "max_tokens": 60,  # blows past the 5-token OTPM limit
    }

    tpm_counter = RateLimitScope("model_per_project", "proj-double-refund:bedrock_mantle/claude-opus").counter("tokens")

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="",
        )
    assert getattr(exc_info.value, "status_code", None) == 429

    tpm_after_pre_call = int(handler.rate_limits.local((tpm_counter,))[0] or 0)
    assert tpm_after_pre_call == 0, f"combined TPM reservation not rolled back: {tpm_after_pre_call}"

    # In the real request lifecycle, async_post_call_failure_hook fires next
    # for a pre-call rejection. It must not refund the same reservation again.
    await handler.async_post_call_failure_hook(
        request_data=data,
        original_exception=exc_info.value,
        user_api_key_dict=user_api_key_dict,
    )

    tpm_after_failure_hook = int(handler.rate_limits.local((tpm_counter,))[0] or 0)
    assert tpm_after_failure_hook == 0, (
        f"combined TPM counter went negative from a double refund: {tpm_after_failure_hook}"
    )


@pytest.mark.parametrize(
    "embedding_input",
    [
        list(range(51)),
        [list(range(25)), list(range(26))],
    ],
)
@pytest.mark.asyncio
async def test_project_itpm_rejects_pretokenized_embedding_input(
    rate_limiter,
    embedding_input,
):
    handler, cache = rate_limiter
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-pretokenized-embedding-itpm"),
        project_id="proj-pretokenized-embedding",
        project_metadata={
            "model_itpm_limit": {"text-embedding-3-small": 50},
        },
    )
    data = {
        "model": "text-embedding-3-small",
        "input": embedding_input,
    }

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_itpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="aembedding",
        )

    assert getattr(exc_info.value, "status_code", None) == 429


@pytest.mark.asyncio
async def test_responses_api_not_misclassified_as_embedding_for_output_estimate(
    rate_limiter,
):
    """
    Regression for a High-severity review finding: the Responses API also
    puts its prompt in data["input"], the same field embeddings use, so the
    output-token estimate treated every Responses call as an embedding and
    reserved zero output tokens. call_type now disambiguates the two: the
    same input-only payload gets zero output tokens for an embedding call
    but a real floor for a Responses API call.
    """
    handler, _cache = rate_limiter

    data = {"input": "describe this image in detail"}

    _, embedding_output_estimate = estimate_input_and_output_tokens(handler, data=data, call_type="aembedding")
    assert embedding_output_estimate == 0

    _, responses_output_estimate = estimate_input_and_output_tokens(handler, data=data, call_type="aresponses")
    assert responses_output_estimate > 0, (
        "Responses API call was misclassified as an embedding and reserved zero output tokens"
    )


@pytest.mark.asyncio
async def test_an_http_responses_request_with_generate_false_keeps_its_output_estimate(rate_limiter):
    handler, _cache = rate_limiter
    data: Final = {"input": "describe this image in detail"}

    assert estimate_input_and_output_tokens(
        handler, data={**data, "generate": False}, call_type="aresponses"
    ) == estimate_input_and_output_tokens(handler, data=data, call_type="aresponses")


@pytest.mark.parametrize(
    ("data", "call_type", "expected_output_tokens"),
    [
        (
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 100,
                "n": 10,
            },
            "acompletion",
            1000,
        ),
        (
            {
                "prompt": "hello",
                "max_tokens": 100,
                "n": 2,
                "best_of": 5,
            },
            "text_completion",
            500,
        ),
        (
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 100,
                "n": 0,
                "best_of": "invalid",
            },
            "acompletion",
            100,
        ),
    ],
)
def test_output_estimate_accounts_for_completion_candidates(
    rate_limiter,
    data,
    call_type,
    expected_output_tokens,
):
    handler, _cache = rate_limiter

    _, estimated_output_tokens = estimate_input_and_output_tokens(
        handler,
        data=data,
        call_type=call_type,
    )

    assert estimated_output_tokens == expected_output_tokens


@pytest.mark.asyncio
async def test_itpm_reservation_accounts_for_audio_content_not_just_text(rate_limiter):
    """
    Regression for the audio half of a Medium-severity review finding:
    litellm.token_counter has no per-type handling for `input_audio`
    content blocks (unlike images, which it does count via
    use_default_image_token_count), so it silently contributes 0 tokens for
    them. Without DEFAULT_AUDIO_TOKEN_ESTIMATE, a burst of audio-heavy
    requests with minimal text would each reserve only the one-token floor
    and blow past the project ITPM limit before post-call reconciliation.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-audio-itpm")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-audio",
        project_metadata={
            # Tighter than DEFAULT_AUDIO_TOKEN_ESTIMATE (300), but far bigger
            # than the handful of tokens the bare text "hi" would cost.
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 50},
        },
    )

    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "base64-audio-bytes", "format": "wav"},
                    },
                ],
            }
        ],
    }

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_itpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="",
        )
    assert getattr(exc_info.value, "status_code", None) == 429, (
        "Expected the audio content to push the ITPM reservation over the "
        "50-token limit; if this doesn't raise, audio content isn't being "
        "counted again."
    )


@pytest.mark.asyncio
async def test_itpm_rejects_large_audio_payload_that_would_pass_flat_estimate(
    rate_limiter,
):
    """
    Regression: a caller placing a long audio clip in one block previously
    reserved only 300 tokens (the flat estimate). With the size-proportional
    estimate, the same clip now reserves proportionally more and must trip
    the ITPM limit when the limit is tuned to exactly expose the difference.

    1 100 000 b64 chars → decoded ≈ 825 000 bytes → 825 000 // 1600 ≈ 515
    tokens > the 400-token limit. The flat estimate (300) would have passed.
    """
    handler, cache = rate_limiter

    large_b64 = "A" * 1_100_000

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-large-audio"),
        project_id="proj-large-audio",
        project_metadata={
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 400},
        },
    )

    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "transcribe this"},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": large_b64, "format": "wav"},
                    },
                ],
            }
        ],
    }

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_itpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="",
        )
    assert getattr(exc_info.value, "status_code", None) == 429, (
        "Large audio payload must exceed the 400-token ITPM limit under the "
        "size-proportional estimate; the old flat-rate estimate (300 tokens) "
        "would have passed this limit silently"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_data"),
    [
        (
            "acompletion",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe this"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "https://example.com/high-resolution.png",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ]
            },
        ),
        (
            "acompletion",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "summarize this"},
                            {
                                "type": "file",
                                "file": {
                                    "filename": "document.pdf",
                                    "file_data": "data:application/pdf;base64,dGVzdA==",
                                },
                            },
                        ],
                    }
                ]
            },
        ),
        (
            "aresponses",
            {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "describe this"},
                            {
                                "type": "input_image",
                                "image_url": "https://example.com/high-resolution.png",
                                "detail": "high",
                            },
                        ],
                    }
                ]
            },
        ),
        (
            "aresponses",
            {"input": "continue", "previous_response_id": "resp-123"},
        ),
    ],
)
async def test_multimodal_requests_reserve_measured_project_itpm_not_full_limit(
    rate_limiter,
    call_type,
    request_data,
):
    """
    Regression: image, file, and previous_response_id requests used to
    reserve the project's whole ITPM limit up front. Because the atomic
    check is ``current + increment > limit``, that made every such request
    429 as soon as the window carried any usage at all and, while in
    flight, blocked every other request for the same project + model. They
    now reserve the token_counter estimate like everything else, so two
    multimodal requests fit in the same window.
    """
    handler, cache = rate_limiter
    model = "bedrock_mantle/claude-opus"
    project_itpm_limit = 10_000
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-multimodal-measured"),
        project_id="project-multimodal-measured",
        project_metadata={"model_itpm_limit": {model: project_itpm_limit}},
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data={"model": model, **request_data},
        call_type=call_type,
    )
    first_stash = get_request_stash()
    assert first_stash is not None
    first_reservation = first_stash.itpm_reserved_tokens
    assert 0 < first_reservation < project_itpm_limit // 2

    _request_stash.set(None)
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data={"model": model, **request_data},
        call_type=call_type,
    )
    second_stash = get_request_stash()
    assert second_stash is not None
    assert second_stash is not first_stash
    assert second_stash.itpm_reserved_tokens == first_reservation


@pytest.mark.asyncio
async def test_responses_api_otpm_output_cap_applied_not_skipped_as_embedding(
    rate_limiter,
):
    """
    Regression for a Greptile P1 finding: the project ITPM/OTPM reservation
    classified any request with data["input"] set as an embedding (no output
    tokens), which also misclassifies the Responses API -- it puts its prompt
    in "input" too, but does generate output. That skipped the output cap
    applied whenever the configured OTPM limit is small enough to need it,
    letting an unbounded Responses generation blow past OTPM before
    post-call reconciliation catches up.

    The cap must land on data["max_output_tokens"], not data["max_tokens"]:
    the Responses-to-chat-completion transformation only reads
    max_output_tokens, so a max_tokens cap is silently dropped before
    provider dispatch (a second Greptile finding on the same code path).
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-responses-otpm-cap")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-responses-otpm",
        project_metadata={
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 40},
        },
    )

    data: dict[str, Any] = {
        "model": "bedrock_mantle/claude-opus",
        "input": "describe this image in detail",
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="aresponses",
    )

    assert data.get("max_output_tokens") is not None, (
        "Responses call was misclassified as an embedding and skipped the OTPM output cap"
    )
    assert data["max_output_tokens"] == 16
    assert data.get("max_tokens") is None, (
        "OTPM output cap was written to max_tokens, which the Responses transformation ignores"
    )


@pytest.mark.asyncio
async def test_explicit_zero_output_responses_call_reserves_effective_provider_minimum(
    rate_limiter,
):
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-responses-zero-output"),
        project_id="proj-responses-zero-output",
        project_metadata={
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 5},
        },
    )

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_otpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data={
                "model": "bedrock_mantle/claude-opus",
                "input": "describe this image in detail",
                "max_output_tokens": 0,
            },
            call_type="aresponses",
        )

    assert getattr(exc_info.value, "status_code", None) == 429


@pytest.mark.asyncio
async def test_responses_api_combined_tpm_output_cap_applied_not_skipped_as_embedding(
    rate_limiter,
):
    """
    Regression for the same misclassification bug in the combined-TPM
    output-cap block of async_pre_call_hook (a second, independent
    `is_embedding = data.get("input") is not None` check). A project with
    only a combined model_tpm_limit (no split itpm/otpm) configured small
    enough to need the output cap must still apply it to a Responses call,
    and must write it to max_output_tokens for the same reason as the OTPM
    case above.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-responses-tpm-cap")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        project_id="proj-responses-tpm",
        project_metadata={
            "model_tpm_limit": {"bedrock_mantle/claude-opus": 40},
        },
    )

    data: dict[str, Any] = {
        "model": "bedrock_mantle/claude-opus",
        "input": "describe this image in detail",
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="aresponses",
    )

    assert data.get("max_output_tokens") is not None, (
        "Responses call was misclassified as an embedding and skipped the combined-TPM output cap"
    )
    assert data["max_output_tokens"] == 16
    assert data.get("max_tokens") is None, (
        "combined-TPM output cap was written to max_tokens, which the Responses transformation ignores"
    )


@pytest.mark.asyncio
async def test_post_call_failure_skips_rpm_only_descriptor_in_tpm_refund(rate_limiter):
    """
    async_post_call_failure_hook skips descriptors without tokens_per_unit
    (e.g. an RPM-only api_key scope) when building the combined-TPM refund ops,
    so a key with rpm_limit but no tpm_limit doesn't receive a spurious refund
    that would drive its counter negative. Covers the continue guard at line 4250.
    """
    handler, cache = rate_limiter

    api_key = hash_token("sk-rpm-only-desc")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=api_key,
        rpm_limit=100,
        project_id="proj-rpm-only-desc",
        project_metadata={"model_tpm_limit": {"gpt-3.5-turbo": 100000}},
    )

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 20,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    rpm_tokens_counter = RateLimitScope("api_key", api_key).counter("tokens")

    await handler.async_post_call_failure_hook(
        request_data=data,
        original_exception=Exception("rejected"),
        user_api_key_dict=user_api_key_dict,
    )

    api_key_tokens_after = int(handler.rate_limits.local((rpm_tokens_counter,))[0] or 0)
    assert api_key_tokens_after >= 0, (
        f"RPM-only api_key scope must not receive a negative TPM refund; got {api_key_tokens_after}"
    )


@pytest.mark.asyncio
async def test_max_output_tokens_prevents_cap_injection(rate_limiter):
    """
    Regression for veria-ai comment: when a Responses API request supplies
    max_output_tokens (the canonical Responses output bound) but not max_tokens
    or max_completion_tokens, the has_explicit_max_tokens check was False, so
    the code injected data["max_tokens"] = capped_floor and silently truncated
    the response.

    With the fix, max_output_tokens is included in the explicit-cap check and
    data["max_tokens"] must NOT be injected when max_output_tokens is already
    set.
    """
    handler, cache = rate_limiter

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-max-output-tokens"),
        project_id="proj-responses-max-output",
        project_metadata={
            "model_otpm_limit": {"mock-model": 100},
        },
    )

    data: dict = {
        "model": "mock-model",
        "input": "Summarise the document",
        "max_output_tokens": 80,
        "litellm_call_id": "test-max-output-tokens",
        "metadata": {},
    }

    try:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type="responses",
        )
    except Exception:
        pass

    assert "max_tokens" not in data, (
        "data['max_tokens'] must not be injected when max_output_tokens is already "
        "set; the cap injection was overriding the caller's explicit output bound"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_data", "cap_field", "reserved_tokens"),
    [
        ("aresponses", {"input": "hello", "max_tokens": 1}, "max_output_tokens", 16),
        (
            "acompletion",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_output_tokens": 1,
            },
            "max_tokens",
            10,
        ),
    ],
)
async def test_output_reservation_ignores_cap_fields_from_other_endpoints(
    rate_limiter,
    call_type,
    request_data,
    cap_field,
    reserved_tokens,
):
    handler, cache = rate_limiter
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token(f"sk-{call_type}"),
        project_id=f"project-{call_type}",
        project_metadata={"model_otpm_limit": {"model": 40}},
    )
    data = {"model": "model", **request_data}

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type=call_type,
    )

    assert data[cap_field] == reserved_tokens
    stash = get_request_stash()
    assert stash is not None
    assert stash.otpm_reserved_tokens == reserved_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type",
    ["agenerate_content", "agenerate_content_stream"],
)
async def test_google_genai_native_contents_reserve_project_itpm(
    rate_limiter,
    call_type,
):
    handler, cache = rate_limiter
    model = "gemini/gemini-2.5-flash"
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-google-genai-native-itpm"),
        project_id="project-google-genai-native-itpm",
        project_metadata={"model_itpm_limit": {model: 10_000}},
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data={
            "model": model,
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Gemini quota input " * 200}],
                }
            ],
        },
        call_type=call_type,
    )

    stash = get_request_stash()
    assert stash is not None
    assert stash.itpm_reserved_tokens > 100


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["rerank", "arerank"])
async def test_rerank_query_and_documents_enforce_project_itpm(
    rate_limiter,
    monkeypatch,
    call_type,
):
    handler, cache = rate_limiter
    captured = {}

    def token_counter(**kwargs):
        captured.update(kwargs)
        return 101

    monkeypatch.setattr("litellm.token_counter", token_counter)
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token(f"sk-{call_type}-itpm"),
        project_id=f"project-{call_type}-itpm",
        project_metadata={"model_itpm_limit": {"rerank-model": 100}},
    )

    with pytest.raises(Exception, match="Rate limit exceeded for model_per_project_itpm") as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data={
                "model": "rerank-model",
                "query": "Which document is most relevant?",
                "documents": ["first document", {"text": "second document"}],
            },
            call_type=call_type,
        )

    assert getattr(exc_info.value, "status_code", None) == 429
    assert captured["text"] == ("Which document is most relevant?\nfirst document\n{'text': 'second document'}")


@pytest.mark.asyncio
async def test_project_io_counters_not_double_charged_when_reservation_disabled(
    monkeypatch,
):
    """With LITELLM_TPM_TOKEN_RESERVATION_ENABLED=false the first
    should_rate_limit pass used to +1 every ITPM/OTPM counter on top of the
    full project ITPM/OTPM reservation it always makes,
    permanently inflating each bucket by one token per request."""
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    cache = DualCache()
    handler = RateLimitHandler(internal_usage_cache=InternalUsageCache(cache))
    assert handler.tpm_reservation_enabled is False

    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-io-no-reservation"),
        project_id="proj-io-no-reservation",
        project_metadata={
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 1000000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 1000000},
        },
    )
    data = {
        "model": "bedrock_mantle/claude-opus",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=cache,
        data=data,
        call_type="",
    )

    stash = get_request_stash()
    assert stash is not None
    assert stash.itpm_reserved_tokens > 0
    assert stash.otpm_reserved_tokens > 0

    for descriptor_key, reserved in (
        ("model_per_project_itpm", stash.itpm_reserved_tokens),
        ("model_per_project_otpm", stash.otpm_reserved_tokens),
    ):
        tokens_counter = RateLimitScope(descriptor_key, "proj-io-no-reservation:bedrock_mantle/claude-opus").counter(
            "tokens"
        )
        cached = handler.rate_limits.local((tokens_counter,))[0]
        assert int(cached or 0) == reserved, (
            f"{descriptor_key} counter {cached} != reserved {reserved}: "
            "first-pass should_rate_limit double-charged the bucket"
        )


@pytest.mark.parametrize(
    ("call_type", "data"),
    [
        (
            "text_completion",
            {
                "messages": [{"role": "user", "content": "ignored"}],
                "prompt": "abcd",
                "input": "ignored",
                "max_tokens": 1,
            },
        ),
        (None, {"prompt": "abcd", "max_tokens": 1}),
        (None, {"prompt": ["abcd", "efgh"], "max_tokens": 1}),
    ],
)
def test_split_token_estimate_selects_endpoint_input(rate_limiter, call_type, data):
    handler, _cache = rate_limiter

    estimated_input, estimated_output = estimate_input_and_output_tokens(
        handler,
        data=data,
        call_type=call_type,
    )

    assert estimated_input > 0
    assert estimated_output == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


_COMPACTION_SUMMARY: Final = "The user planned a Tokyo trip."
_NEXT_TURN: Final = {"type": "message", "role": "user", "content": "And Osaka?"}
_COMPACTED_INPUT: Final = [
    {"type": "message", "role": "user", "content": "Plan a Tokyo trip. " * 200},
    {"type": "message", "role": "assistant", "content": "Day one, Asakusa. " * 200},
    {
        "type": "compaction",
        "id": "cmp_1",
        "encrypted_content": json.dumps({"type": "compaction", "content": _COMPACTION_SUMMARY}),
    },
    _NEXT_TURN,
]
_SUMMARY_INPUT: Final = [{"type": "message", "role": "user", "content": _COMPACTION_SUMMARY}, _NEXT_TURN]


def test_reservation_counts_a_compaction_item_by_its_summary(rate_limiter):
    handler, _cache = rate_limiter
    padded_item: Final = {
        **_COMPACTED_INPUT[2],
        "encrypted_content": json.dumps(
            {"type": "compaction", "content": _COMPACTION_SUMMARY, "opaque_state": "x" * 4000}
        ),
    }

    assert estimate_input_and_output_tokens(
        handler,
        data={"model": "gpt-4o", "input": [padded_item, _NEXT_TURN], "max_output_tokens": 1},
        call_type="aresponses",
    ) == estimate_input_and_output_tokens(
        handler, data={"model": "gpt-4o", "input": _COMPACTED_INPUT[2:], "max_output_tokens": 1}, call_type="aresponses"
    )


_QUOTA_TEXT: Final = "a" * 400
_QUOTA_JSON_TEXT: Final = '{"type":"input_image","image_url":"data:image/png;base64,AAAA"}'


@pytest.mark.parametrize(
    ("call_type", "request_data", "expected"),
    [
        ("acompletion", {"messages": [{"role": "user", "content": _QUOTA_TEXT}], "max_tokens": 16}, (100, 16)),
        ("acompletion", {"messages": [{"role": "user", "content": _QUOTA_JSON_TEXT}], "max_tokens": 16}, (15, 16)),
        (
            "anthropic_messages",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t",
                                "content": [{"type": "text", "text": _QUOTA_TEXT}],
                            }
                        ],
                    }
                ],
                "max_tokens": 16,
            },
            (0, 16),
        ),
        (
            "acompletion",
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "t", "type": "function", "function": {"name": "f", "arguments": _QUOTA_TEXT}}
                        ],
                    }
                ],
                "max_tokens": 16,
            },
            (0, 16),
        ),
        ("aresponses", {"input": _QUOTA_TEXT, "max_output_tokens": 16}, (100, 16)),
        ("aresponses", {"input": _QUOTA_TEXT, "instructions": "b" * 400, "max_output_tokens": 16}, (200, 16)),
        (
            "aresponses",
            {"input": [{"role": "user", "content": _QUOTA_TEXT}], "instructions": "b" * 400, "max_output_tokens": 16},
            (207, 16),
        ),
        (
            "aresponses",
            {
                "input": [
                    {
                        "type": "file_search_call",
                        "id": "f",
                        "status": "completed",
                        "queries": ["q"],
                        "results": [
                            {
                                "file_id": "file_1",
                                "filename": "result.txt",
                                "attributes": {},
                                "score": 1,
                                "text": _QUOTA_TEXT,
                            }
                        ],
                    }
                ],
                "max_output_tokens": 16,
            },
            (146, 16),
        ),
        (
            "aresponses",
            {
                "input": [{"type": "custom_tool_call_output", "call_id": "t", "output": _QUOTA_JSON_TEXT}],
                "max_output_tokens": 16,
            },
            (32, 16),
        ),
        ("aresponses", {"input": "", "instructions": "b" * 400}, (100, 1024)),
        ("aembedding", {"input": [_QUOTA_TEXT]}, (100, 0)),
        ("atext_completion", {"prompt": [_QUOTA_TEXT], "max_tokens": 16}, (100, 16)),
    ],
)
def test_media_correction_preserves_exact_non_media_reservations(
    rate_limiter: tuple[RateLimitHandler, DualCache],
    call_type: str,
    request_data: dict[str, object],
    expected: tuple[int, int],
) -> None:
    handler, _ = rate_limiter
    assert estimate_input_and_output_tokens(handler, request_data, call_type=call_type) == expected


def _quota_media_payload(kind: str, compressed: bool) -> str:
    output: Final = io.BytesIO()
    if kind == "image":
        Image.new("RGB", (1024, 1024)).save(output, format="PNG", compress_level=9 if compressed else 0)
    else:
        sample_rate: Final = 8000 if compressed else 48000
        with sf.SoundFile(output, "w", samplerate=sample_rate, channels=1, format="WAV") as audio:
            audio.buffer_write(b"\0" * (sample_rate * 2), dtype="int16")
    return base64.b64encode(output.getvalue()).decode()


def _quota_media_request(kind: str, payload: str, call_type: str) -> dict[str, object]:
    block: Final = (
        {"type": "input_audio", "input_audio": {"data": payload, "format": "wav"}}
        if kind == "audio"
        else {"type": "input_image", "image_url": "data:image/png;base64," + payload}
        if call_type == "aresponses"
        else {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}}
        if call_type == "anthropic_messages"
        else {"type": "image_url", "image_url": {"url": "data:image/png;base64," + payload}}
    )
    content: Final = (
        [{"type": "tool_result", "tool_use_id": "t", "content": [block]}]
        if call_type == "anthropic_messages"
        else [block]
    )
    field: Final = "input" if call_type == "aresponses" else "messages"
    return {
        "model": "gpt-6-astra",
        field: [{"role": "user", "content": content}],
        "max_tokens": 16,
        "max_output_tokens": 16,
    }


@pytest.mark.parametrize(
    ("kind", "call_type"),
    [
        ("image", "acompletion"),
        ("image", "aresponses"),
        ("image", "anthropic_messages"),
        ("audio", "acompletion"),
        ("audio", "aresponses"),
    ],
)
def test_media_reservation_is_independent_of_encoding_and_preserves_request(
    rate_limiter: tuple[RateLimitHandler, DualCache], kind: str, call_type: str
) -> None:
    handler, _ = rate_limiter
    compressed: Final = _quota_media_request(kind, _quota_media_payload(kind, True), call_type)
    uncompressed: Final = _quota_media_request(kind, _quota_media_payload(kind, False), call_type)
    original: Final = copy.deepcopy(uncompressed)
    estimate: Final = estimate_input_and_output_tokens(handler, uncompressed, call_type=call_type)
    assert estimate == estimate_input_and_output_tokens(handler, compressed, call_type=call_type)
    assert estimate[0] > 0 and estimate[1] == 16
    assert uncompressed == original


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["acompletion", "aresponses"])
@pytest.mark.parametrize("limit", [1000, 20000])
async def test_media_pre_call_rejects_tight_quota_and_reserves_sufficient_quota(
    rate_limiter: tuple[RateLimitHandler, DualCache], call_type: str, limit: int
) -> None:
    handler, cache = rate_limiter
    request: Final = {
        key: value
        for key, value in _quota_media_request("image", _quota_media_payload("image", True), call_type).items()
        if key not in ("max_tokens", "max_output_tokens")
    }
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-media-quota"), tpm_limit=limit)
    if limit == 1000:
        with pytest.raises(HTTPException) as error:
            await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=request, call_type=call_type)
        assert error.value.status_code == 429
        return
    await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=request, call_type=call_type)
    stash: Final = get_request_stash()
    assert stash is not None
    expected: Final = estimate_input_and_output_tokens(
        handler, request, call_type=call_type, min_configured_tpm_limit=limit
    )
    assert stash.reserved_tokens == sum(expected)
    assert expected[0] > 1000 and expected[1] >= expected[0]


_EMBEDDING_MODEL: Final = "gemini-embedding-2"
_EMBEDDING_CAPTION: Final = "a red bicycle leaning on a wall"


def _embedding_media_uri(kind: str, compressed: bool) -> str:
    mime: Final = "image/png" if kind == "image" else "audio/wav"
    return f"data:{mime};base64,{_quota_media_payload(kind, compressed)}"


@pytest.mark.parametrize("kind", ["image", "audio"])
@pytest.mark.parametrize(
    "shape",
    ["string", "list", "file_block", "with_caption", "combined"],
)
def test_embedding_media_input_is_estimated_independently_of_encoding(
    rate_limiter: tuple[RateLimitHandler, DualCache], kind: str, shape: str
) -> None:
    handler, _ = rate_limiter

    def embedding_request(uri: str) -> dict[str, object]:
        shapes: Final[dict[str, object]] = {
            "string": uri,
            "list": [uri],
            "file_block": [{"type": "file", "file": {"file_data": uri}}],
            "with_caption": [_EMBEDDING_CAPTION, uri],
            "combined": [[_EMBEDDING_CAPTION, uri]],
        }
        return {"model": _EMBEDDING_MODEL, "input": shapes[shape]}

    uncompressed: Final = embedding_request(_embedding_media_uri(kind, False))
    original: Final = copy.deepcopy(uncompressed)
    estimate: Final = estimate_input_and_output_tokens(handler, uncompressed, call_type="aembedding")
    assert estimate == estimate_input_and_output_tokens(
        handler, embedding_request(_embedding_media_uri(kind, True)), call_type="aembedding"
    )
    assert 0 < estimate[0] < 2_000 and estimate[1] == 0
    assert uncompressed == original


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_embedding_media_input_costs_the_same_as_chat_media(
    rate_limiter: tuple[RateLimitHandler, DualCache], kind: str
) -> None:
    handler, _ = rate_limiter
    uri: Final = _embedding_media_uri(kind, False)
    chat_block: Final = (
        {"type": "image_url", "image_url": {"url": uri}}
        if kind == "image"
        else {"type": "input_audio", "input_audio": {"data": _quota_media_payload(kind, False), "format": "wav"}}
    )
    chat_input_tokens, _ = estimate_input_and_output_tokens(
        handler,
        {"model": _EMBEDDING_MODEL, "messages": [{"role": "user", "content": [chat_block]}]},
        call_type="acompletion",
    )
    caption_tokens, _ = estimate_input_and_output_tokens(
        handler, {"model": _EMBEDDING_MODEL, "input": [_EMBEDDING_CAPTION]}, call_type="aembedding"
    )

    assert estimate_input_and_output_tokens(
        handler, {"model": _EMBEDDING_MODEL, "input": uri}, call_type="aembedding"
    ) == (chat_input_tokens, 0)
    assert estimate_input_and_output_tokens(
        handler, {"model": _EMBEDDING_MODEL, "input": [_EMBEDDING_CAPTION, uri]}, call_type="aembedding"
    ) == (caption_tokens + chat_input_tokens, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
async def test_project_token_limit_admits_image_embedding_and_still_rejects_long_text(
    rate_limiter: tuple[RateLimitHandler, DualCache], limit_field: str
) -> None:
    handler, cache = rate_limiter
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token(f"sk-embedding-image-{limit_field}"),
        project_id=f"proj-embedding-image-{limit_field}",
        project_metadata={limit_field: {_EMBEDDING_MODEL: 75_000}},
    )
    image_uri: Final = _embedding_media_uri("image", False)
    long_text: Final = "word " * 80_000

    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={"model": _EMBEDDING_MODEL, "input": image_uri},
        call_type="aembedding",
    )
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={"model": _EMBEDDING_MODEL, "input": long_text},
            call_type="aembedding",
        )
    assert error.value.status_code == 429
    assert len(image_uri) > len(long_text)


_EMBEDDING_FILE_MIMES: Final = MappingProxyType({"pdf": "application/pdf", "video": "video/mp4"})


def _embedding_file_uri(kind: str) -> str:
    return f"data:{_EMBEDDING_FILE_MIMES[kind]};base64,{base64.b64encode(bytes(range(256)) * 1200).decode()}"


def _embedding_uri(kind: str) -> str:
    return _embedding_file_uri(kind) if kind in _EMBEDDING_FILE_MIMES else _embedding_media_uri(kind, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize("kind", ["pdf", "video"])
@pytest.mark.parametrize("shape", ["data_uri", "file_block"])
async def test_project_token_limit_admits_document_embedding_up_to_the_model_input_limit(
    rate_limiter: tuple[RateLimitHandler, DualCache], limit_field: str, kind: str, shape: str
) -> None:
    handler, cache = rate_limiter
    uri: Final = _embedding_file_uri(kind)
    model_input_limit: Final = get_model_info(_EMBEDDING_MODEL)["max_input_tokens"]
    assert isinstance(model_input_limit, int) and len(uri) // 4 > 75_000 > model_input_limit

    def project_auth(limit: int) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            api_key=hash_token(f"sk-embedding-{kind}-{shape}-{limit_field}-{limit}"),
            project_id=f"proj-embedding-{kind}-{shape}-{limit_field}-{limit}",
            project_metadata={limit_field: {_EMBEDDING_MODEL: limit}},
        )

    item: Final = uri if shape == "data_uri" else {"type": "file", "file": {"file_data": uri}}
    request: Final = {"model": _EMBEDDING_MODEL, "input": [_EMBEDDING_CAPTION, item]}
    await handler.async_pre_call_hook(
        user_api_key_dict=project_auth(75_000), cache=cache, data=dict(request), call_type="aembedding"
    )
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=project_auth(model_input_limit // 2),
            cache=cache,
            data=dict(request),
            call_type="aembedding",
        )
    assert error.value.status_code == 429


_TEXT_ONLY_EMBEDDING_MODEL: Final = "text-embedding-3-small"


@pytest.mark.parametrize("kind", ["image", "audio", "pdf", "video"])
def test_text_only_embedding_model_counts_data_uri_as_text(
    rate_limiter: tuple[RateLimitHandler, DualCache], kind: str
) -> None:
    handler, _ = rate_limiter
    uri: Final = _embedding_uri(kind)

    assert estimate_input_and_output_tokens(
        handler, {"model": _TEXT_ONLY_EMBEDDING_MODEL, "input": [_EMBEDDING_CAPTION, uri]}, call_type="aembedding"
    ) == estimate_input_and_output_tokens(
        handler,
        {"model": _TEXT_ONLY_EMBEDDING_MODEL, "input": [_EMBEDDING_CAPTION, "x" * len(uri)]},
        call_type="aembedding",
    )


def _project_limited_embedding_call(
    limit_field: str, backends: tuple[str, ...], kind: str = "image", limit: int = 75_000
) -> tuple[RateLimitHandler, DualCache, UserAPIKeyAuth, dict[str, object]]:
    cache: Final = DualCache()
    handler: Final = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache), media_model_resolver=lambda _model, _team_id: backends
    )
    scope: Final = f"{limit_field}-{kind}-{limit}-{'-'.join(backends)}"
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token(f"sk-embedding-backends-{scope}"),
        project_id=f"proj-embedding-backends-{scope}",
        project_metadata={limit_field: {"team-embedder": limit}},
    )
    return handler, cache, auth, {"model": "team-embedder", "input": _embedding_uri(kind)}


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize(
    ("backends", "kind"),
    [
        ((_TEXT_ONLY_EMBEDDING_MODEL,), "image"),
        ((_EMBEDDING_MODEL, _TEXT_ONLY_EMBEDDING_MODEL), "image"),
        (("voyage/voyage-multimodal-3.5",), "image"),
        (("oci/cohere.embed-v4.0",), "image"),
        (("bedrock/us.twelvelabs.marengo-embed-2-7-v1:0",), "image"),
        (("bedrock/twelvelabs.marengo-embed-3-0-v1:0",), "image"),
        (("bedrock/amazon.nova-2-multimodal-embeddings-v1:0",), "pdf"),
        (("unregistered-embedder",), "image"),
    ],
    ids=["text", "mixed", "voyage", "oci", "marengo_2_7", "marengo_3", "nova_pdf", "unresolvable"],
)
async def test_project_token_limit_rejects_embedding_media_a_backend_reads_as_text(
    limit_field: str, backends: tuple[str, ...], kind: str
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(limit_field, backends, kind)

    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=request, call_type="aembedding")
    assert error.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize(
    "backend",
    [
        _EMBEDDING_MODEL,
        "bedrock/amazon.titan-embed-image-v1",
        "bedrock/async_invoke/amazon.nova-2-multimodal-embeddings-v1:0",
    ],
    ids=["gemini", "titan", "nova_async_invoke"],
)
async def test_project_token_limit_admits_image_embedding_through_an_alias_of_an_image_backend(
    limit_field: str, backend: str
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(limit_field, (backend,))

    await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=request, call_type="aembedding")
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**request, "input": "word " * 100_000},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize(
    "backend",
    ["bedrock/us.twelvelabs.marengo-embed-2-7-v1:0", "bedrock/twelvelabs.marengo-embed-3-0-v1:0"],
    ids=["marengo_2_7", "marengo_3"],
)
@pytest.mark.parametrize("input_type_field", ["input_type", "inputType"])
@pytest.mark.parametrize("encoding", ["data_uri", "raw_base64"])
async def test_project_token_limit_admits_an_image_marengo_is_asked_to_read_as_an_image(
    limit_field: str, backend: str, input_type_field: str, encoding: str
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(limit_field, (backend,))
    image_request: Final = {**request, "input": _encoded_image(encoding), input_type_field: "image"}

    await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=image_request, call_type="aembedding")
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**request, "input": "word " * 100_000},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


def _encoded_image(encoding: str) -> str:
    uri: Final = _embedding_uri("image")
    payload: Final = uri.split(",", 1)[1]
    return {
        "data_uri": uri,
        "raw_base64": payload,
        "octet_stream_data_uri": f"data:application/octet-stream;base64,{payload}",
        "s3_uri": "s3://bucket/photo.jpg",
    }[encoding]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize("backend", [_EMBEDDING_MODEL, "unregistered-embedder"])
async def test_project_token_limit_counts_raw_base64_as_text_on_a_backend_that_reads_it_as_text(
    limit_field: str, backend: str
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(limit_field, (backend,))

    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**request, "input": _encoded_image("raw_base64"), "input_type": "image"},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


async def _assert_reserved_as_media(
    limit_field: str, backends: tuple[str, ...], fields: dict[str, object], minimum: int
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(limit_field, backends)
    await handler.async_pre_call_hook(
        user_api_key_dict=auth, cache=cache, data={**request, **fields}, call_type="aembedding"
    )
    below_media_handler, below_media_cache, below_media_auth, _ = _project_limited_embedding_call(
        limit_field, backends, limit=minimum - 1
    )
    with pytest.raises(HTTPException) as error:
        await below_media_handler.async_pre_call_hook(
            user_api_key_dict=below_media_auth,
            cache=below_media_cache,
            data={**request, **fields},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


def _voyage_content(shape: str) -> object:
    image: Final = _embedding_uri("image")
    return {
        "image_url": [{"content": [{"type": "image_url", "image_url": image}]}],
        "image_url_object": [{"content": [{"type": "image_url", "image_url": {"url": image}}]}],
        "image_url_remote": {"content": [{"type": "image_url", "image_url": "https://example.com/photo.png"}]},
        "image_base64": [{"content": [{"type": "image_base64", "image_base64": image}]}],
        "data_label_and_image": ["data: a label", {"content": [{"type": "image_base64", "image_base64": image}]}],
        "text_and_image": [
            {"content": [{"type": "text", "text": _EMBEDDING_CAPTION}, {"type": "image_base64", "image_base64": image}]}
        ],
        "video_base64": [{"content": [{"type": "video_base64", "video_base64": _embedding_file_uri("video")}]}],
    }[shape]


# Voyage bills one token per 560 pixels and each image as 50,000 to 2,000,000 pixels, verified 2026-12-12:
# https://docs.voyageai.com/docs/multimodal-embeddings and https://docs.voyageai.com/docs/pricing
_VOYAGE_SQUARE_PHOTO_TOKENS: Final = math.ceil(1024 * 1024 / 560)
_VOYAGE_SMALLEST_BILLED_IMAGE_TOKENS: Final = math.ceil(50_000 / 560)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize(
    ("shape", "minimum"),
    [
        ("image_url", _VOYAGE_SQUARE_PHOTO_TOKENS),
        ("image_url_object", _VOYAGE_SQUARE_PHOTO_TOKENS),
        ("image_url_remote", _VOYAGE_SMALLEST_BILLED_IMAGE_TOKENS),
        ("image_base64", _VOYAGE_SQUARE_PHOTO_TOKENS),
        ("data_label_and_image", _VOYAGE_SQUARE_PHOTO_TOKENS),
        ("text_and_image", _VOYAGE_SQUARE_PHOTO_TOKENS),
        ("video_base64", DEFAULT_IMAGE_TOKEN_COUNT),
    ],
)
async def test_project_token_limit_reserves_a_voyage_content_part_as_media(
    limit_field: str, shape: str, minimum: int
) -> None:
    await _assert_reserved_as_media(
        limit_field, ("voyage/voyage-multimodal-3.5",), {"input": _voyage_content(shape)}, minimum=minimum
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
async def test_project_token_limit_admits_a_remote_voyage_image_under_a_limit_below_the_largest_billed_image(
    limit_field: str,
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(
        limit_field, ("voyage/voyage-multimodal-3.5",), limit=1_000
    )
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={**request, "input": _voyage_content("image_url_remote")},
        call_type="aembedding",
    )
    stash: Final = get_request_stash()
    reserved: Final = stash.itpm_reserved_tokens if limit_field == "model_itpm_limit" else stash.reserved_tokens
    assert _VOYAGE_SMALLEST_BILLED_IMAGE_TOKENS <= reserved < _VOYAGE_SMALLEST_BILLED_IMAGE_TOKENS + 50


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    [
        ({"model": "voyage-multimodal-3.5", "custom_llm_provider": "voyage"}, {}),
        ({"model": "voyage/voyage-multimodal-3.5"}, {"base_model": "voyage-multimodal-3"}),
    ],
    ids=["bare_model_with_custom_llm_provider", "bare_base_model"],
)
async def test_project_token_limit_reserves_a_voyage_photo_as_media_when_the_provider_is_set_apart(
    limit_field: str, litellm_params: dict[str, str], model_info: dict[str, str]
) -> None:
    from litellm import Router
    from litellm.proxy.hooks.parallel_request_limiter_v3 import _resolve_media_models

    router: Final = Router(
        model_list=[
            {
                "model_name": "photos",
                "litellm_params": {**litellm_params, "api_key": "k"},
                "model_info": {"id": "v1", **model_info},
            }
        ]
    )
    await _assert_reserved_as_media(
        limit_field,
        _resolve_media_models(router, "photos", None),
        {"input": _voyage_content("image_base64")},
        minimum=_VOYAGE_SQUARE_PHOTO_TOKENS,
    )


@pytest.mark.asyncio
async def test_project_token_limit_counts_a_voyage_content_image_as_text_on_a_backend_that_reads_it_as_text() -> None:
    handler, cache, auth, request = _project_limited_embedding_call("model_tpm_limit", (_EMBEDDING_MODEL,))

    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**request, "input": _voyage_content("image_base64")},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


def _marengo_media_fields(input_kind: str, image: str) -> dict[str, object]:
    return (
        {"input_type": "text_image", "media_source": image}
        if input_kind == "text_image"
        else {"inputType": "multi_input", "media_sources": {"front": image, "back": image}}
    )


_MARENGO_3: Final = "bedrock/twelvelabs.marengo-embed-3-0-v1:0"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize("encoding", ["data_uri", "raw_base64", "octet_stream_data_uri", "s3_uri"])
@pytest.mark.parametrize(("input_kind", "image_count"), [("text_image", 1), ("multi_input", 2)])
async def test_project_token_limit_reserves_marengo_3_media_sources_as_images(
    limit_field: str, encoding: str, input_kind: str, image_count: int
) -> None:
    await _assert_reserved_as_media(
        limit_field,
        (_MARENGO_3,),
        {"input": _EMBEDDING_CAPTION, **_marengo_media_fields(input_kind, _encoded_image(encoding))},
        minimum=DEFAULT_IMAGE_TOKEN_COUNT * image_count,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize(("input_kind", "image_count"), [("text_image", 1), ("multi_input", 2)])
async def test_project_token_limit_reserves_marengo_3_media_sources_once_per_input_text(
    limit_field: str, input_kind: str, image_count: int
) -> None:
    await _assert_reserved_as_media(
        limit_field,
        (_MARENGO_3,),
        {
            "input": [_EMBEDDING_CAPTION, _EMBEDDING_CAPTION, _EMBEDDING_CAPTION],
            **_marengo_media_fields(input_kind, _encoded_image("s3_uri")),
        },
        minimum=DEFAULT_IMAGE_TOKEN_COUNT * image_count * 3,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize("encoding", ["data_uri", "raw_base64", "octet_stream_data_uri", "s3_uri"])
async def test_project_token_limit_reserves_each_image_in_a_marengo_input_list(limit_field: str, encoding: str) -> None:
    await _assert_reserved_as_media(
        limit_field,
        (_MARENGO_3,),
        {"input": [_encoded_image(encoding), _encoded_image(encoding)], "input_type": "image"},
        minimum=DEFAULT_IMAGE_TOKEN_COUNT * 2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["model_tpm_limit", "model_itpm_limit"])
@pytest.mark.parametrize("encoding", ["data_uri", "raw_base64"])
@pytest.mark.parametrize("input_kind", ["text_image", "multi_input"])
async def test_project_token_limit_counts_marengo_3_input_text_as_text_beside_media_sources(
    limit_field: str, encoding: str, input_kind: str
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(limit_field, (_MARENGO_3,))

    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={
                **request,
                "input": _encoded_image(encoding),
                **_marengo_media_fields(input_kind, _encoded_image("s3_uri")),
            },
            call_type="aembedding",
        )
    assert error.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("input_kind", ["text_image", "multi_input"])
async def test_project_token_limit_ignores_media_sources_on_a_backend_that_is_not_marengo(input_kind: str) -> None:
    handler, cache, auth, request = _project_limited_embedding_call(
        "model_tpm_limit", (_EMBEDDING_MODEL,), limit=DEFAULT_IMAGE_TOKEN_COUNT - 1
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={**request, "input": _EMBEDDING_CAPTION, **_marengo_media_fields(input_kind, _encoded_image("s3_uri"))},
        call_type="aembedding",
    )
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**request, "input": "word " * DEFAULT_IMAGE_TOKEN_COUNT},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


@pytest.mark.asyncio
async def test_project_token_limit_memory_stays_linear_when_many_input_texts_share_many_media_sources() -> None:
    count: Final = 4_000
    handler, cache, auth, request = _project_limited_embedding_call(
        "model_tpm_limit", (_EMBEDDING_MODEL,), limit=10_000_000
    )
    data: Final = {
        **request,
        "input": [_EMBEDDING_CAPTION] * count,
        "inputType": "multi_input",
        "media_sources": {f"view-{index}": _encoded_image("s3_uri") for index in range(count)},
    }

    tracemalloc.start()
    try:
        await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=data, call_type="aembedding")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 32 * 1024 * 1024


def _malformed_embedding_uri(shape: str) -> str:
    payload: Final = _quota_media_payload("image", False)
    whole_quanta: Final = payload.rstrip("=")[: len(payload.rstrip("=")) // 4 * 4]
    words: Final = "word " * 100_000
    return {
        "no_comma": f"data:audio/wav;base64{words}",
        "text_payload": f"data:image/png;base64,{words}",
        "no_base64_marker": f"data:image/png,{payload}",
        "header_past_256_chars": f"data:image/png;{'x' * 300};base64,{payload}",
        "noncanonical_padding": f"data:image/png;base64,{whole_quanta}AB==",
        "padding_mid_payload": f"data:image/png;base64,{whole_quanta}AA==AAAA",
        "length_not_multiple_of_4": f"data:image/png;base64,{whole_quanta}A",
    }[shape]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape",
    [
        "no_comma",
        "text_payload",
        "no_base64_marker",
        "header_past_256_chars",
        "noncanonical_padding",
        "padding_mid_payload",
        "length_not_multiple_of_4",
    ],
)
async def test_project_token_limit_counts_a_malformed_data_uri_as_text(
    rate_limiter: tuple[RateLimitHandler, DualCache], shape: str
) -> None:
    handler, cache = rate_limiter
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token(f"sk-embedding-malformed-{shape}"),
        project_id=f"proj-embedding-malformed-{shape}",
        project_metadata={"model_tpm_limit": {_EMBEDDING_MODEL: 75_000}},
    )

    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={"model": _EMBEDDING_MODEL, "input": _malformed_embedding_uri(shape)},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["cohere/embed-v4.0", "cohere.embed-v4:0"], ids=["cohere", "bedrock_cohere"])
async def test_project_token_limit_counts_a_mixed_batch_as_text_when_the_backend_types_the_whole_batch(
    backend: str,
) -> None:
    handler, cache, auth, request = _project_limited_embedding_call("model_tpm_limit", (backend,))
    image_uri: Final = request["input"]

    await handler.async_pre_call_hook(
        user_api_key_dict=auth, cache=cache, data={**request, "input": [image_uri, image_uri]}, call_type="aembedding"
    )
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**request, "input": [image_uri, _EMBEDDING_CAPTION]},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


@pytest.mark.asyncio
async def test_project_itpm_limit_reserves_media_tokens_for_an_image_embedding(
    rate_limiter: tuple[RateLimitHandler, DualCache],
) -> None:
    handler, cache = rate_limiter
    image_uri: Final = _embedding_media_uri("image", False)
    image_tokens, _ = estimate_input_and_output_tokens(
        handler, {"model": _EMBEDDING_MODEL, "input": image_uri}, call_type="aembedding"
    )
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-embedding-image-itpm-media"),
        project_id="proj-embedding-image-itpm-media",
        project_metadata={"model_itpm_limit": {_EMBEDDING_MODEL: image_tokens // 2}},
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={"model": _EMBEDDING_MODEL, "input": _EMBEDDING_CAPTION},
        call_type="aembedding",
    )
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={"model": _EMBEDDING_MODEL, "input": image_uri},
            call_type="aembedding",
        )
    assert error.value.status_code == 429


@pytest.mark.asyncio
async def test_ptu_pre_call_weights_media_input_and_output() -> None:
    cache: Final = DualCache()
    ceiling: Final = PTUTeamCeiling(
        model_group="gpt-6-astra", tpm_limit=10000, output_to_input_ratio=4, cached_input_ratio=0
    )

    def resolve_ceiling(team: str, model: str) -> PTUTeamCeiling | None:
        return ceiling if (team, model) == ("test-team", "gpt-6-astra") else None

    handler: Final = RateLimitHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve_ceiling
    )
    request: Final = _quota_media_request("image", _quota_media_payload("image", True), "acompletion")
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-media-ptu"), team_id="test-team"),
        cache=cache,
        data=request,
        call_type="acompletion",
    )
    stash: Final = get_request_stash()
    assert stash is not None
    assert (
        stash.ptu_reserved_tokens
        == estimate_image_tokens("gpt-6-astra", "data:image/png;base64," + _quota_media_payload("image", True)) + 4 * 16
    )


@pytest.mark.asyncio
async def test_project_fallback_keeps_legacy_audio_estimate_and_output_policy(
    rate_limiter: tuple[RateLimitHandler, DualCache],
) -> None:
    handler, cache = rate_limiter
    unsupported: Final = {"type": "unsupported_content"}
    with pytest.raises(UnsupportedContentTypeError):
        token_counter(model="gpt-6-astra", messages=[{"role": "user", "content": [unsupported]}])
    request: Final = {
        "model": "gpt-6-astra",
        "messages": [
            {
                "role": "user",
                "content": [
                    unsupported,
                    {
                        "type": "input_audio",
                        "input_audio": {"data": _quota_media_payload("audio", True), "format": "wav"},
                    },
                ],
            }
        ],
    }
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-media-project"),
        project_id="media-project",
        project_metadata={"model_itpm_limit": {"gpt-6-astra": 1000}, "model_otpm_limit": {"gpt-6-astra": 1000}},
    )
    await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=request, call_type="acompletion")
    stash: Final = get_request_stash()
    assert stash is not None
    assert stash.itpm_reserved_tokens == DEFAULT_AUDIO_TOKEN_ESTIMATE
    assert stash.otpm_reserved_tokens == 1


@pytest.mark.asyncio
async def test_single_anthropic_image_exceeds_tight_quota_with_explicit_output_cap(
    rate_limiter: tuple[RateLimitHandler, DualCache],
) -> None:
    handler, cache = rate_limiter
    request: Final = {
        "model": "anthropic/claude-haiku-5-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": _quota_media_payload("image", True),
                        },
                    }
                ],
            }
        ],
        "max_tokens": 64,
    }
    with pytest.raises(HTTPException) as error:
        await handler.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-claude-media-quota"), tpm_limit=500),
            cache=cache,
            data=request,
            call_type="anthropic_messages",
        )
    assert error.value.status_code == 429


_BRIDGED_USAGE: Final = MappingProxyType({"input_tokens": 20, "output_tokens": 6})
_BRIDGED_MESSAGE: Final = MappingProxyType(
    {
        "id": "msg_bridged",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "Hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": dict(_BRIDGED_USAGE),
    }
)
_BRIDGED_SSE: Final = "".join(
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
    for event in (
        {
            "type": "message_start",
            "message": {
                **_BRIDGED_MESSAGE,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": _BRIDGED_USAGE["input_tokens"], "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": _BRIDGED_USAGE["output_tokens"]},
        },
        {"type": "message_stop"},
    )
)


class _SuccessLogged(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["agenerate_content", "agenerate_content_stream"])
async def test_generate_content_bridged_to_chat_completions_settles_its_hold_to_the_tokens_used(
    rate_limiter, monkeypatch: pytest.MonkeyPatch, call_type: str
) -> None:
    handler, cache = rate_limiter
    logged: Final = _SuccessLogged()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [handler, logged])
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-bridged-settle"), tpm_limit=2000)
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}]}]
    config: Final = {"maxOutputTokens": 800}
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={
            "model": "anthropic/claude-haiku-5-5",
            "contents": contents,
            "generationConfig": config,
            "litellm_call_id": "bridged-settle",
        },
        call_type=call_type,
    )
    stash: Final = get_request_stash()
    assert stash is not None and stash.reserved_tokens > 800
    counters: Final = tuple(RateLimitScope(*scope).counter("tokens") for scope in sorted(stash.reserved_scopes))

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/messages").mock(
            return_value=httpx.Response(200, text=_BRIDGED_SSE, headers={"content-type": "text/event-stream"})
            if call_type == "agenerate_content_stream"
            else httpx.Response(200, json=dict(_BRIDGED_MESSAGE))
        )
        response: Final = await getattr(litellm.google_genai, call_type)(
            model="anthropic/claude-haiku-5-5",
            contents=contents,
            config=config,
            api_base="http://upstream.test",
            api_key="k",
            litellm_call_id="bridged-settle",
            metadata={"user_api_key_hash": auth.api_key},
        )
        if call_type == "agenerate_content_stream":
            assert [chunk async for chunk in response]
    await asyncio.wait_for(logged.logged.wait(), timeout=5)

    used: Final = _BRIDGED_USAGE["input_tokens"] + _BRIDGED_USAGE["output_tokens"]
    assert [float(value or 0) for value in handler.rate_limits.local(counters)] == [used] * len(counters)
