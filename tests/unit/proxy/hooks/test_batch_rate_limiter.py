"""
Tests for `tpd_limit` (tokens per day) enforcement on batch submissions.

A batch's rows are scheduled by the provider, so a caller cannot keep a large
batch under a per-minute RPM/TPM budget. Scopes that configure `tpd_limit`
are charged against a 24h token window instead of their minute counters.
"""

import base64
import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastapi import HTTPException
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm import DualCache
from litellm.batches.batch_utils import estimate_batch_entry_tokens
from litellm.constants import BATCH_TPD_WINDOW_SECONDS
from litellm.models.managed_files import BatchInputFileSummary, BatchInputRowGroup
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.batch_input_file_summary import MAX_BATCH_ROW_MODELS
from litellm.proxy.hooks.batch_rate_limiter import (
    BatchFileUsage,
    PROXY_BatchRateLimiter,
    batch_pool_group_of,
    wildcard_route_of,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    PROJECT_ITPM_DESCRIPTOR_KEY,
    PROXY_MaxParallelRequestsHandler_v3,
    get_batch_rate_limiter,
    no_max_tokens_output_floor,
    run_scoped,
)
from litellm.proxy.utils import InternalUsageCache, hash_token
from litellm.redis.stores.rate_limits import RateLimitScope, RateLimitStore
from litellm.types.llms.openai import ChatCompletionUserMessage, LiteLLMBatchCreateRequest, OpenAIFileObject
from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter


class _Clock:
    def __init__(self, start: datetime):
        self.now = start

    def __call__(self) -> datetime:
        return self.now


def _make_limiters(clock: _Clock | None = None, rate_limit_store: RateLimitStore | None = None):
    internal_usage_cache = InternalUsageCache(dual_cache=DualCache())
    rate_limiter = PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=internal_usage_cache, time_provider=clock, rate_limit_store=rate_limit_store
    )
    batch_limiter = get_batch_rate_limiter(rate_limiter)
    assert batch_limiter is not None
    return internal_usage_cache, rate_limiter, batch_limiter


async def _counter(internal_usage_cache, rate_limiter, descriptor_key, value, rate_limit_type):
    (raw,) = rate_limiter.rate_limits.local((RateLimitScope(descriptor_key, value).counter(rate_limit_type),))
    return int(raw or 0)


@pytest.mark.asyncio
async def test_batch_over_rpm_and_tpm_but_under_tpd_is_accepted():
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()
    api_key = hash_token("tpd-key")
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, rpm_limit=1, tpm_limit=10, tpd_limit=1000)

    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=user_api_key_dict,
        data={},
        batch_usage=BatchFileUsage(total_tokens=500, request_count=50),
    )

    assert await _counter(internal_usage_cache, rate_limiter, "api_key_tpd", api_key, "tokens") == 500
    assert await _counter(internal_usage_cache, rate_limiter, "api_key", api_key, "requests") == 0
    assert await _counter(internal_usage_cache, rate_limiter, "api_key", api_key, "tokens") == 0


@pytest.mark.asyncio
async def test_cumulative_batch_tokens_over_tpd_returns_429_with_remaining_daily_window():
    window_start = datetime(2026, 9, 13, 8, 0, 0, tzinfo=timezone.utc)
    clock = _Clock(window_start)
    _internal_usage_cache, _rate_limiter, batch_limiter = _make_limiters(clock)
    user_api_key_dict = UserAPIKeyAuth(api_key=hash_token("tpd-key-2"), rpm_limit=1, tpd_limit=1000)

    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=user_api_key_dict,
        data={},
        batch_usage=BatchFileUsage(total_tokens=600, request_count=6),
    )
    clock.now = datetime(2026, 9, 13, 11, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(HTTPException) as exc:
        await batch_limiter._check_and_increment_batch_counters(
            user_api_key_dict=user_api_key_dict,
            data={},
            batch_usage=BatchFileUsage(total_tokens=600, request_count=6),
        )

    assert exc.value.status_code == 429
    assert "api_key_tpd" in str(exc.value.detail)
    assert "600 tokens but only 400 tokens remaining out of 1000 TPD limit" in str(exc.value.detail)
    assert exc.value.headers["retry-after"] == str(BATCH_TPD_WINDOW_SECONDS - 3 * 3600)
    assert exc.value.headers["reset_at"] == "2026-09-14 08:00:00 UTC"


def _make_native_limiter() -> tuple[InternalUsageCache, RustParallelRequestLimiter]:
    internal_usage_cache: Final = InternalUsageCache(dual_cache=DualCache())
    return internal_usage_cache, RustParallelRequestLimiter(internal_usage_cache=internal_usage_cache)


async def _submit_counted_batch(
    monkeypatch: pytest.MonkeyPatch,
    rate_limiter: RustParallelRequestLimiter,
    user_api_key_dict: UserAPIKeyAuth,
    usage: BatchFileUsage,
) -> None:
    async def counted(*_: object, **__: object) -> BatchFileUsage:
        return usage

    monkeypatch.setattr(PROXY_BatchRateLimiter, "count_input_file_usage", counted)
    await rate_limiter.async_pre_call_hook(
        user_api_key_dict,
        DualCache(),
        {"model": _BATCH_MODEL, "input_file_id": "file-counted", "endpoint": "/v1/chat/completions"},
        "acreate_batch",
    )


@pytest.mark.asyncio
async def test_failed_batch_submission_refunds_tpd_tokens(monkeypatch: pytest.MonkeyPatch):
    internal_usage_cache, rate_limiter = _make_native_limiter()
    api_key = hash_token("tpd-refund-key")
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, rpm_limit=1, tpd_limit=1000)

    await _submit_counted_batch(
        monkeypatch, rate_limiter, user_api_key_dict, BatchFileUsage(total_tokens=600, request_count=6)
    )
    await rate_limiter.async_post_call_failure_hook(
        request_data={},
        original_exception=RuntimeError("provider rejected the file"),
        user_api_key_dict=user_api_key_dict,
    )

    assert await _counter(internal_usage_cache, rate_limiter, "api_key_tpd", api_key, "tokens") == 0
    await _submit_counted_batch(
        monkeypatch, rate_limiter, user_api_key_dict, BatchFileUsage(total_tokens=1000, request_count=10)
    )
    assert await _counter(internal_usage_cache, rate_limiter, "api_key_tpd", api_key, "tokens") == 1000


@pytest.mark.asyncio
async def test_tpd_refund_applies_once_and_only_to_daily_counters(monkeypatch: pytest.MonkeyPatch):
    internal_usage_cache, rate_limiter = _make_native_limiter()
    team_key = UserAPIKeyAuth(
        api_key=hash_token("tpd-refund-team-key"),
        rpm_limit=100,
        tpm_limit=10_000,
        team_id="team-r",
        team_tpd_limit=5000,
    )

    await _submit_counted_batch(monkeypatch, rate_limiter, team_key, BatchFileUsage(total_tokens=800, request_count=8))
    await rate_limiter.async_post_call_failure_hook(
        request_data={}, original_exception=RuntimeError("boom"), user_api_key_dict=team_key
    )
    await rate_limiter.async_post_call_failure_hook(
        request_data={}, original_exception=RuntimeError("boom"), user_api_key_dict=team_key
    )

    assert await _counter(internal_usage_cache, rate_limiter, "team_tpd", "team-r", "tokens") == 0
    assert await _counter(internal_usage_cache, rate_limiter, "api_key", team_key.api_key, "tokens") == 800
    assert await _counter(internal_usage_cache, rate_limiter, "api_key", team_key.api_key, "requests") == 8


@pytest.mark.asyncio
async def test_rejected_batch_leaves_nothing_to_refund():
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()
    api_key = hash_token("tpd-rejected-key")
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, tpd_limit=100)

    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=user_api_key_dict, data={}, batch_usage=BatchFileUsage(total_tokens=90, request_count=9)
    )
    with pytest.raises(HTTPException):
        await batch_limiter._check_and_increment_batch_counters(
            user_api_key_dict=user_api_key_dict, data={}, batch_usage=BatchFileUsage(total_tokens=20, request_count=2)
        )
    await rate_limiter.async_post_call_failure_hook(
        request_data={}, original_exception=RuntimeError("429 bubbled up"), user_api_key_dict=user_api_key_dict
    )

    assert await _counter(internal_usage_cache, rate_limiter, "api_key_tpd", api_key, "tokens") == 90


@pytest.mark.asyncio
async def test_batch_without_tpd_still_enforces_minute_rpm():
    _internal_usage_cache, _rate_limiter, batch_limiter = _make_limiters()
    user_api_key_dict = UserAPIKeyAuth(api_key=hash_token("rpm-only-key"), rpm_limit=1, tpm_limit=1000)

    with pytest.raises(HTTPException) as exc:
        await batch_limiter._check_and_increment_batch_counters(
            user_api_key_dict=user_api_key_dict,
            data={},
            batch_usage=BatchFileUsage(total_tokens=50, request_count=5),
        )

    assert exc.value.status_code == 429
    assert "RPM limit" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_team_tpd_replaces_team_minute_limits_but_key_minute_limits_still_apply():
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()
    team_key = UserAPIKeyAuth(
        api_key=hash_token("team-key"),
        team_id="team-1",
        team_rpm_limit=1,
        team_tpm_limit=10,
        team_tpd_limit=5000,
    )

    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=team_key,
        data={},
        batch_usage=BatchFileUsage(total_tokens=800, request_count=8),
    )
    assert await _counter(internal_usage_cache, rate_limiter, "team_tpd", "team-1", "tokens") == 800
    assert await _counter(internal_usage_cache, rate_limiter, "team", "team-1", "requests") == 0

    key_rpm_in_team_with_tpd = UserAPIKeyAuth(
        api_key=hash_token("team-key-2"),
        rpm_limit=1,
        team_id="team-1",
        team_tpd_limit=5000,
    )
    with pytest.raises(HTTPException) as exc:
        await batch_limiter._check_and_increment_batch_counters(
            user_api_key_dict=key_rpm_in_team_with_tpd,
            data={},
            batch_usage=BatchFileUsage(total_tokens=10, request_count=2),
        )
    assert exc.value.status_code == 429
    assert "api_key:" in str(exc.value.detail)
    assert "RPM limit" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_end_user_tpd_is_enforced_per_end_user():
    _internal_usage_cache, _rate_limiter, batch_limiter = _make_limiters()
    first_customer = UserAPIKeyAuth(
        api_key=hash_token("shared-key"), end_user_id="customer-a", end_user_rpm_limit=1, end_user_tpd_limit=100
    )
    second_customer = UserAPIKeyAuth(
        api_key=hash_token("shared-key"), end_user_id="customer-b", end_user_rpm_limit=1, end_user_tpd_limit=100
    )

    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=first_customer, data={}, batch_usage=BatchFileUsage(total_tokens=90, request_count=9)
    )
    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=second_customer, data={}, batch_usage=BatchFileUsage(total_tokens=90, request_count=9)
    )
    with pytest.raises(HTTPException) as exc:
        await batch_limiter._check_and_increment_batch_counters(
            user_api_key_dict=first_customer, data={}, batch_usage=BatchFileUsage(total_tokens=20, request_count=2)
        )
    assert exc.value.status_code == 429
    assert "end_user_tpd: customer-a" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_tpd_only_key_is_not_skipped_as_having_no_limits():
    _internal_usage_cache, _rate_limiter, batch_limiter = _make_limiters()
    descriptors = await batch_limiter._create_batch_rate_limit_descriptors(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("tpd-only"), tpd_limit=100),
        data={},
    )
    assert batch_limiter._has_applicable_batch_rate_limits(descriptors) is True


@pytest.mark.asyncio
async def test_online_descriptors_ignore_tpd_limit():
    _internal_usage_cache, rate_limiter, _batch_limiter = _make_limiters()
    api_key = hash_token("online-key")
    scoped = await run_scoped(
        rate_limiter,
        UserAPIKeyAuth(api_key=api_key, rpm_limit=5, tpd_limit=100, team_id="t", team_tpd_limit=9),
        {"model": "gpt-4o"},
        {"kind": "request"},
        {"kind": "build"},
    )
    descriptors = scoped.descriptors
    assert [(d["key"], d["rate_limit"]["window_size"]) for d in descriptors] == [("api_key", rate_limiter.window_size)]


@pytest.fixture(params=["Europe/Paris", "Asia/Kolkata", "America/Los_Angeles"])
def process_timezone(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield request.param
    monkeypatch.undo()
    time.tzset()


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="switching the process timezone needs time.tzset()")
@pytest.mark.asyncio
async def test_batch_rate_limit_error_reports_reset_time_in_utc_on_a_non_utc_proxy(process_timezone: str) -> None:
    window_start: Final = datetime(2026, 9, 13, 8, 0, 0, tzinfo=timezone.utc)
    clock: Final = _Clock(window_start)
    _internal_usage_cache, _rate_limiter, batch_limiter = _make_limiters(clock)
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("tpd-key-utc"), rpm_limit=1, tpd_limit=1000)

    await batch_limiter._check_and_increment_batch_counters(
        user_api_key_dict=user_api_key_dict,
        data={},
        batch_usage=BatchFileUsage(total_tokens=600, request_count=6),
    )
    clock.now = datetime(2026, 9, 13, 11, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(HTTPException) as exc:
        await batch_limiter._check_and_increment_batch_counters(
            user_api_key_dict=user_api_key_dict,
            data={},
            batch_usage=BatchFileUsage(total_tokens=600, request_count=6),
        )

    assert exc.value.status_code == 429
    assert exc.value.headers["retry-after"] == str(BATCH_TPD_WINDOW_SECONDS - 3 * 3600)
    assert exc.value.headers["reset_at"] == "2026-09-14 08:00:00 UTC"
    assert str(exc.value.detail).endswith("Limit resets at: 2026-09-14 08:00:00 UTC")


_BATCH_MODEL: Final = "gpt-3.5-turbo"
_MANAGED_DEPLOYMENT_ALIAS: Final = "managed-deployment-alias"
_MANAGED_FILE_ID: Final = (
    "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9vY3RldC1zdHJlYW07dW5pZmllZF9pZCxyZWdyZXNzaW9uLXRlc3QtZmlsZQ=="
)


class _BatchBody(TypedDict):
    model: ReadOnly[str]
    messages: ReadOnly[Sequence[ChatCompletionUserMessage]]


class _BatchLine(TypedDict):
    custom_id: ReadOnly[str]
    method: ReadOnly[Literal["POST"]]
    url: ReadOnly[Literal["/v1/chat/completions"]]
    body: ReadOnly[_BatchBody]


@pytest.fixture
def openai_files(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> respx.MockRouter:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock


def _batch_rows(messages: Sequence[str]) -> tuple[_BatchLine, ...]:
    return tuple(
        _BatchLine(
            custom_id=f"request-{i}",
            method="POST",
            url="/v1/chat/completions",
            body=_BatchBody(model=_BATCH_MODEL, messages=(ChatCompletionUserMessage(role="user", content=message),)),
        )
        for i, message in enumerate(messages, start=1)
    )


def _serve_file(router: respx.MockRouter, file_id: str, rows: Sequence[_BatchLine]) -> respx.Route:
    jsonl: Final = "\n".join(json.dumps(row) for row in rows)
    return router.get(f"https://api.openai.com/v1/files/{file_id}/content").mock(
        return_value=httpx.Response(200, content=jsonl.encode())
    )


def _token_counter_total(rows: Sequence[_BatchLine]) -> int:
    return sum(litellm.token_counter(model=row["body"]["model"], messages=row["body"]["messages"]) for row in rows)


def _create_batch_data(input_file_id: str) -> LiteLLMBatchCreateRequest:
    return LiteLLMBatchCreateRequest(model=_BATCH_MODEL, input_file_id=input_file_id)


@pytest.mark.asyncio
async def test_count_input_file_usage_matches_token_counter(openai_files: respx.MockRouter):
    _, _, batch_limiter = _make_limiters()
    rows: Final = _batch_rows(("Hello", "Hi there", "Hey"))
    content_route: Final = _serve_file(openai_files, "file-abc123", rows)

    usage: Final = await batch_limiter.count_input_file_usage(file_id="file-abc123", custom_llm_provider="openai")

    assert content_route.call_count == 1
    assert usage.request_count == 3
    assert usage.total_tokens == _token_counter_total(rows)


@pytest.mark.asyncio
async def test_count_input_file_usage_estimates_whole_unsupported_native_row(openai_files: respx.MockRouter) -> None:
    _, _, batch_limiter = _make_limiters()
    row: Final = b'{"request":{"contents":[{"parts":[{"text":"hello"},{"fileData":{}}]}]}}'
    openai_files.get("https://api.openai.com/v1/files/file-native/content").mock(
        return_value=httpx.Response(200, content=row)
    )

    usage: Final = await batch_limiter.count_input_file_usage(file_id="file-native", custom_llm_provider="openai")

    assert usage.request_count == 1
    assert usage.total_tokens == estimate_batch_entry_tokens(row)


@pytest.mark.asyncio
async def test_batch_rate_limit_single_file_under_and_over_tpm(openai_files: respx.MockRouter):
    small_rows: Final = _batch_rows(("Hello", "Hi", "Hey"))
    big_rows: Final = _batch_rows(
        ("This is a longer message that will consume more tokens from the rate limit. " * 100,) * 3
    )
    _serve_file(openai_files, "file-small", small_rows)
    _serve_file(openai_files, "file-big", big_rows)
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="test-key-123", tpm_limit=200, rpm_limit=10)
    _, _, small_limiter = _make_limiters()

    data_small: Final = dict(_create_batch_data("file-small"))
    result: Final = await small_limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=data_small,
        call_type="acreate_batch",
    )

    assert result is data_small
    assert data_small["_batch_token_count"] == _token_counter_total(small_rows)
    assert data_small["_batch_request_count"] == 3

    _, _, big_limiter = _make_limiters()
    with pytest.raises(HTTPException) as exc_info:
        await big_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=DualCache(),
            data=dict(_create_batch_data("file-big")),
            call_type="acreate_batch",
        )
    assert exc_info.value.status_code == 429
    assert "tokens" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_batch_rate_limit_cumulative_tpm_rejects_second_request(openai_files: respx.MockRouter):
    _, _, batch_limiter = _make_limiters()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="test-key-456", tpm_limit=200, rpm_limit=10)
    first_rows: Final = _batch_rows(("This message has some content to reach about 100 tokens total. " * 4,) * 2)
    second_rows: Final = _batch_rows(
        ("This is another message with more content to exceed the remaining limit. " * 11,) * 2
    )
    _serve_file(openai_files, "file-1", first_rows)
    _serve_file(openai_files, "file-2", second_rows)
    first_tokens: Final = _token_counter_total(first_rows)
    assert first_tokens <= 200 < first_tokens + _token_counter_total(second_rows)

    first_data: Final = dict(_create_batch_data("file-1"))
    first_result: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=first_data,
        call_type="acreate_batch",
    )
    assert first_result is first_data
    assert first_data["_batch_token_count"] == first_tokens

    with pytest.raises(HTTPException) as exc_info:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=DualCache(),
            data=dict(_create_batch_data("file-2")),
            call_type="acreate_batch",
        )
    assert exc_info.value.status_code == 429
    assert "tokens" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_batch_rate_limiter_reads_a_provider_file_with_user_context(openai_files: respx.MockRouter):
    _, _, batch_limiter = _make_limiters()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test-key-managed-files", user_id="test-user-abc123", tpm_limit=500, rpm_limit=10
    )
    rows: Final = _batch_rows(("This is a test message for batch rate limiting with managed files. " * 5,) * 3)
    content_route: Final = _serve_file(openai_files, "file-abc123", rows)

    data: Final = dict(_create_batch_data("file-abc123"))
    result: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=data,
        call_type="acreate_batch",
    )

    assert content_route.call_count == 1
    assert result is data
    assert data["_batch_token_count"] == _token_counter_total(rows)
    assert data["_batch_request_count"] == 3


@pytest.mark.asyncio
async def test_batch_rate_limiter_without_user_context(openai_files: respx.MockRouter):
    _, _, batch_limiter = _make_limiters()
    rows: Final = _batch_rows(("Hello",))
    content_route: Final = _serve_file(openai_files, "file-abc123", rows)

    usage_without_context: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123", custom_llm_provider="openai", user_api_key_dict=None
    )
    usage_with_context: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123",
        custom_llm_provider="openai",
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key", user_id="test-user-123"),
    )

    assert content_route.call_count == 2
    assert usage_without_context.request_count == usage_with_context.request_count == 1
    assert usage_without_context.total_tokens == usage_with_context.total_tokens == _token_counter_total(rows)


@pytest.mark.asyncio
async def test_batch_input_without_a_model_is_read_through_the_team_deployment(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm import Router
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "openai/*",
                    "litellm_params": {
                        "model": "openai/*",
                        "api_key": "sk-team",
                        "api_base": "https://team.example/v1",
                    },
                    "model_info": {"id": "team-openai", "team_id": "team-1"},
                }
            ]
        ),
    )
    _, _, batch_limiter = _make_limiters()
    rows: Final = _batch_rows(("Hello",))
    environment_route: Final = _serve_file(openai_files, "file-abc123", rows)
    team_route: Final = openai_files.get("https://team.example/v1/files/file-abc123/content").mock(
        return_value=httpx.Response(200, content="\n".join(json.dumps(row) for row in rows).encode())
    )
    team_key: Final = UserAPIKeyAuth(api_key="sk", team_id="team-1", team_models=["openai/*"], models=[_BATCH_MODEL])
    teamless_key: Final = UserAPIKeyAuth(api_key="sk")

    team_usage: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123", custom_llm_provider="openai", user_api_key_dict=team_key, data={}
    )
    teamless_usage: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123", custom_llm_provider="openai", user_api_key_dict=teamless_key, data={}
    )

    assert team_route.call_count == 1
    assert team_route.calls.last.request.headers["authorization"] == "Bearer sk-team"
    assert environment_route.call_count == 1
    assert environment_route.calls.last.request.headers["authorization"] == "Bearer sk-test"
    assert team_usage.total_tokens == teamless_usage.total_tokens == _token_counter_total(rows)

    forwarded_usage: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123",
        custom_llm_provider="openai",
        user_api_key_dict=team_key,
        data={"api_key": "sk-forwarded"},
    )

    assert team_route.call_count == 2
    assert team_route.calls.last.request.headers["authorization"] == "Bearer sk-forwarded"
    assert environment_route.call_count == 1
    assert forwarded_usage.total_tokens == _token_counter_total(rows)


_ROUTED_FILE_URL: Final = "https://routed.example/v1/files/file-abc123/content"


def _serve_file_to_the_deployment_key(rows: Sequence[_BatchLine]) -> Callable[[httpx.Request], httpx.Response]:
    jsonl: Final = "\n".join(json.dumps(row) for row in rows).encode()

    def respond(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != "Bearer sk-deployment":
            return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})
        return httpx.Response(200, content=jsonl)

    return respond


async def _model_routed_batch_data(
    openai_files: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    query_string: bytes,
    routing_headers: tuple[tuple[bytes, bytes], ...],
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[dict[str, object], respx.Route]:
    from starlette.requests import Request

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "routed-batch-model",
                    "litellm_params": {
                        "model": f"openai/{_BATCH_MODEL}",
                        "api_key": "sk-deployment",
                        "api_base": "https://routed.example/v1",
                    },
                    "model_info": {"id": "routed-batch-deployment"},
                }
            ]
        ),
    )
    file_route: Final = openai_files.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key(_batch_rows(("Hello " * 50,)))
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/batches",
            "raw_path": b"/v1/batches",
            "root_path": "",
            "scheme": "http",
            "server": ("proxy.test", 80),
            "client": ("127.0.0.1", 50000),
            "query_string": query_string,
            "headers": [(b"content-type", b"application/json"), *routing_headers],
        }
    )
    data: Final = await add_litellm_data_to_request(
        data={
            "input_file_id": "file-abc123",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "api_key": "sk-not-the-deployment-key",
        },
        request=request,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
    )
    return data, file_route


_MODEL_ROUTES: Final = pytest.mark.parametrize(
    "query_string, routing_headers",
    [(b"model=routed-batch-model", ()), (b"", ((b"x-litellm-model", b"routed-batch-model"),))],
    ids=["query", "header"],
)


@pytest.mark.asyncio
@_MODEL_ROUTES
async def test_model_routed_batch_is_counted_with_the_deployment_key_not_the_request_key(
    openai_files: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    query_string: bytes,
    routing_headers: tuple[tuple[bytes, bytes], ...],
):
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch"), tpm_limit=1)
    data, file_route = await _model_routed_batch_data(
        openai_files, monkeypatch, query_string, routing_headers, user_api_key_dict
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as exc:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=DualCache(), data=data, call_type="acreate_batch"
        )

    assert exc.value.status_code == 429
    assert file_route.call_count == 1


@pytest.mark.asyncio
@_MODEL_ROUTES
async def test_model_routed_batch_is_charged_to_the_project_cap_of_the_model_it_routes_to(
    openai_files: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    query_string: bytes,
    routing_headers: tuple[tuple[bytes, bytes], ...],
):
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-batch"),
        project_id="project-1",
        project_metadata={"model_batch_enqueued_token_limit": {"routed-batch-model": 1}},
    )
    data, _ = await _model_routed_batch_data(
        openai_files, monkeypatch, query_string, routing_headers, user_api_key_dict
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as exc:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=DualCache(), data=data, call_type="acreate_batch"
        )

    assert exc.value.status_code == 429
    assert "project_model: project-1:routed-batch-model" in str(exc.value.detail)


async def _install_managed_file_hook(
    openai_files: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[_BatchLine],
    file_id: str = _MANAGED_FILE_ID,
    model_name: str = _BATCH_MODEL,
) -> tuple[respx.Route, respx.Route]:
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm import Router
    from litellm.models.managed_files import LiteLLM_ManagedFileTable
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import is_base64_encoded_unified_file_id
    from litellm.proxy.utils import ProxyLogging

    assert is_base64_encoded_unified_file_id(file_id)
    provider_route: Final = _serve_file(openai_files, "file-provider-1", rows)
    unrouted_managed_read: Final = _serve_file(openai_files, file_id, rows)
    row: Final = LiteLLM_ManagedFileTable(
        unified_file_id=file_id,
        model_mappings={"deployment-1": "file-provider-1"},
        flat_model_file_ids=["file-provider-1"],
        created_by="test-user-regression",
        team_id="team-owner",
    )
    file_cache: Final = InternalUsageCache(dual_cache=DualCache())
    await file_cache.async_set_cache(key=file_id, value=row.model_dump(), litellm_parent_otel_span=None)
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=row)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.proxy_hook_mapping["managed_files"] = _PROXY_LiteLLMManagedFiles(
        internal_usage_cache=file_cache, prisma_client=prisma_client
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": f"openai/{_BATCH_MODEL}", "api_key": "sk-test"},
                "model_info": {"id": "deployment-1"},
            },
            {
                "model_name": _MANAGED_DEPLOYMENT_ALIAS,
                "litellm_params": {"model": f"openai/{_BATCH_MODEL}", "api_key": "sk-test"},
                "model_info": {"id": "deployment-1-alias"},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    return provider_route, unrouted_managed_read


@pytest.mark.asyncio
async def test_a_managed_batch_file_charges_only_the_project_cap_of_the_model_it_routes_to(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

    priority_group: Final = f"{_BATCH_MODEL}-priority"
    managed_file_id: Final = base64.urlsafe_b64encode(
        f"litellm_proxy:application/octet-stream;unified_id,priority-batch;target_model_names,{priority_group}".encode()
    ).decode()
    await _install_managed_file_hook(
        openai_files, monkeypatch, _batch_rows(("Hello",) * 3), file_id=managed_file_id, model_name=priority_group
    )
    _, _, batch_limiter = _make_limiters()
    data: Final = {"input_file_id": managed_file_id}

    result: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="test-key-regression",
            user_id="test-user-regression",
            team_id="team-owner",
            project_id="priority-project",
            project_metadata={"model_batch_enqueued_token_limit": {priority_group: 1000000, _BATCH_MODEL: 1}},
        ),
        cache=DualCache(),
        data=data,
        call_type="acreate_batch",
    )

    assert result is data
    stash: Final = get_request_stash()
    assert stash is not None and stash.batch_enqueued_reservation is not None
    assert [scope.value for scope in stash.batch_enqueued_reservation.scopes] == [f"priority-project:{priority_group}"]


@pytest.mark.asyncio
async def test_a_project_cap_on_the_routed_model_lifts_per_minute_limits_off_a_managed_batch_file(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    priority_group: Final = f"{_BATCH_MODEL}-priority"
    managed_file_id: Final = base64.urlsafe_b64encode(
        f"litellm_proxy:application/octet-stream;unified_id,priority-minute;target_model_names,{priority_group}".encode()
    ).decode()
    await _install_managed_file_hook(
        openai_files, monkeypatch, _batch_rows(("Hello",) * 3), file_id=managed_file_id, model_name=priority_group
    )
    _, _, batch_limiter = _make_limiters()
    data: Final = {"input_file_id": managed_file_id}

    result: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="test-key-regression",
            user_id="test-user-regression",
            team_id="team-owner",
            tpm_limit=1,
            project_id="priority-project",
            project_metadata={"model_batch_enqueued_token_limit": {priority_group: 1000000}},
        ),
        cache=DualCache(),
        data=data,
        call_type="acreate_batch",
    )

    assert result is data


@pytest.mark.asyncio
async def test_managed_file_is_read_through_the_managed_files_hook_with_user_context(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    rows: Final = _batch_rows(("Test message for regression",))
    provider_route, unrouted_managed_read = await _install_managed_file_hook(openai_files, monkeypatch, rows)
    standard_route: Final = _serve_file(openai_files, "file-abc123", rows)
    _, _, batch_limiter = _make_limiters()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test-key-regression", user_id="test-user-regression", tpm_limit=1000, rpm_limit=10
    )

    managed_usage: Final = await batch_limiter.count_input_file_usage(
        file_id=_MANAGED_FILE_ID, custom_llm_provider="openai", user_api_key_dict=user_api_key_dict
    )
    standard_usage: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123", custom_llm_provider="openai", user_api_key_dict=user_api_key_dict
    )

    assert provider_route.call_count == 1
    assert standard_route.call_count == 1
    assert not unrouted_managed_read.called
    assert managed_usage.request_count == standard_usage.request_count == 1
    assert managed_usage.total_tokens == standard_usage.total_tokens == _token_counter_total(rows)


@pytest.mark.asyncio
async def test_managed_file_of_another_tenant_is_denied_before_it_is_read(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    rows: Final = _batch_rows(("Test message for regression",))
    provider_route, unrouted_managed_read = await _install_managed_file_hook(openai_files, monkeypatch, rows)
    _, _, batch_limiter = _make_limiters()
    outsider: Final = UserAPIKeyAuth(api_key="test-key-outsider", user_id="outsider", team_id="team-other", tpm_limit=1)

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=outsider,
            cache=DualCache(),
            data=dict(_create_batch_data(_MANAGED_FILE_ID)),
            call_type="acreate_batch",
        )

    assert denied.value.status_code == 403
    assert not provider_route.called
    assert not unrouted_managed_read.called


_GEMINI_DEPLOYMENT_MODEL: Final = "gemini-3.8-flash"
_GEMINI_PROVIDER_FILE: Final = "files/abc123"
_GEMINI_DOWNLOAD_URL: Final = "https://generativelanguage.googleapis.com/download/v1beta/files/abc123:download"


def _gemini_rows_as_uploaded() -> bytes:
    return "\n".join(json.dumps(row) for row in _batch_rows(("Say hi", "Say hello there"))).encode()


async def _install_gemini_managed_file(
    openai_files: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    file_id: str,
    summary: BatchInputFileSummary | None,
    uploaded_bytes: int = 0,
    model_mappings: dict[str, str] | None = None,
    model_list: list[dict[str, object]] | None = None,
) -> respx.Route:
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm import Router
    from litellm.models.managed_files import LiteLLM_ManagedFileTable
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import ProxyLogging

    refused_download: Final = openai_files.get(_GEMINI_DOWNLOAD_URL).mock(
        return_value=httpx.Response(
            400,
            json={"error": {"code": 400, "message": "Only GENERATED files can be downloaded.", "status": "INVALID_ARGUMENT"}},
        )
    )
    row: Final = LiteLLM_ManagedFileTable(
        unified_file_id=file_id,
        file_object=OpenAIFileObject(
            id=file_id,
            object="file",
            bytes=uploaded_bytes,
            created_at=0,
            filename="rows.jsonl",
            purpose="batch",
            status="uploaded",
        ),
        model_mappings=model_mappings or {"gemini-deployment": _GEMINI_PROVIDER_FILE},
        flat_model_file_ids=[_GEMINI_PROVIDER_FILE],
        created_by="test-user-regression",
        team_id="team-owner",
        batch_input_summary=summary,
    )
    file_cache: Final = InternalUsageCache(dual_cache=DualCache())
    await file_cache.async_set_cache(key=file_id, value=row.model_dump(), litellm_parent_otel_span=None)
    prisma_client: Final = MagicMock()

    async def stored_row(where: dict[str, object]) -> LiteLLM_ManagedFileTable | None:
        return row if where.get("unified_file_id") == file_id else None

    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(side_effect=stored_row)

    async def rows_matching(where: dict[str, object]) -> list[LiteLLM_ManagedFileTable]:
        unified_ids: Final = (where.get("unified_file_id") or {}).get("in", ())
        provider_ids: Final = (where.get("flat_model_file_ids") or {}).get("hasSome", ())
        matches: Final = file_id in unified_ids or bool(set(row.flat_model_file_ids) & set(provider_ids))
        return [row] if matches else []

    prisma_client.db.litellm_managedfiletable.find_many = AsyncMock(side_effect=rows_matching)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.proxy_hook_mapping["managed_files"] = _PROXY_LiteLLMManagedFiles(
        internal_usage_cache=file_cache, prisma_client=prisma_client
    )
    router: Final = Router(
        model_list=model_list
        or [
            {
                "model_name": "gemini-batch",
                "litellm_params": {"model": f"gemini/{_GEMINI_DEPLOYMENT_MODEL}", "api_key": "gemini-test-key"},
                "model_info": {"id": "gemini-deployment", "mode": "batch"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    return refused_download


def _gemini_managed_file_id(name: str) -> str:
    return base64.urlsafe_b64encode(
        f"litellm_proxy:application/jsonl;unified_id,{name};target_model_names,gemini-batch".encode()
    ).decode()


def _uploaded_gemini_summary() -> BatchInputFileSummary:
    from litellm.proxy.hooks.batch_input_file_summary import summarize_upload_to_deployment

    summary: Final = summarize_upload_to_deployment(
        {"file": ("rows.jsonl", _gemini_rows_as_uploaded(), "application/jsonl"), "purpose": "batch"},
        _GEMINI_DEPLOYMENT_MODEL,
    )
    assert summary is not None
    return summary


def _caller_with_enqueued_allowance(limit: int) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=hash_token("sk-gemini-batch"),
        user_id="test-user-regression",
        team_id="team-owner",
        metadata={"batch_enqueued_token_limit": limit},
    )


@pytest.mark.asyncio
async def test_a_gemini_batch_over_the_key_allowance_is_refused_with_the_count_taken_at_upload(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    file_id: Final = _gemini_managed_file_id("over-allowance")
    summary: Final = _uploaded_gemini_summary()
    refused_download: Final = await _install_gemini_managed_file(openai_files, monkeypatch, file_id, summary)
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = sum(group.input_tokens for group in summary.row_groups)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens - 1),
            cache=DualCache(),
            data={"input_file_id": file_id},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {batch_tokens} tokens" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_a_gemini_batch_within_the_key_allowance_reserves_the_count_taken_at_upload(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

    file_id: Final = _gemini_managed_file_id("within-allowance")
    summary: Final = _uploaded_gemini_summary()
    refused_download: Final = await _install_gemini_managed_file(openai_files, monkeypatch, file_id, summary)
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = sum(group.input_tokens for group in summary.row_groups)
    data: Final = {"input_file_id": file_id}

    result: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens),
        cache=DualCache(),
        data=data,
        call_type="acreate_batch",
    )

    assert result is data
    stash: Final = get_request_stash()
    assert stash is not None and stash.batch_enqueued_reservation is not None
    assert stash.batch_enqueued_reservation.tokens == batch_tokens
    assert data["_batch_request_count"] == 2
    assert not refused_download.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("allowance", "admitted"), [(1_000_000, True), (5, False)])
async def test_a_gemini_file_uploaded_before_counting_is_held_to_an_estimate_from_its_size(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, allowance: int, admitted: bool
):
    from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

    file_id: Final = _gemini_managed_file_id(f"uncounted-{allowance}")
    uploaded_bytes: Final = len(_gemini_rows_as_uploaded())
    refused_download: Final = await _install_gemini_managed_file(
        openai_files, monkeypatch, file_id, None, uploaded_bytes=uploaded_bytes
    )
    _, _, batch_limiter = _make_limiters()
    estimate: Final = estimate_batch_entry_tokens(_gemini_rows_as_uploaded())
    data: Final = {"input_file_id": file_id}
    hook: Final = batch_limiter.async_pre_call_hook(
        user_api_key_dict=_caller_with_enqueued_allowance(allowance), cache=DualCache(), data=data, call_type="acreate_batch"
    )

    if admitted:
        assert await hook is data
        stash: Final = get_request_stash()
        assert stash is not None and stash.batch_enqueued_reservation is not None
        assert stash.batch_enqueued_reservation.tokens == estimate
    else:
        with pytest.raises(HTTPException) as refused:
            await hook
        assert refused.value.status_code == 429
        assert f"Batch requires {estimate} tokens" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_a_gemini_file_with_no_count_and_no_recorded_size_is_refused_instead_of_let_through(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    file_id: Final = _gemini_managed_file_id("uncounted-unsized")
    refused_download: Final = await _install_gemini_managed_file(openai_files, monkeypatch, file_id, None)
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(1_000_000),
            cache=DualCache(),
            data={"input_file_id": file_id},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert refused.value.detail.startswith(f"LiteLLM could not read batch input file {file_id}")
    assert "upload it through LiteLLM again" in refused.value.detail
    assert not refused_download.called


def _gemini_proxy_without_a_file_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "gemini-batch",
                    "litellm_params": {"model": f"gemini/{_GEMINI_DEPLOYMENT_MODEL}", "api_key": "gemini-test-key"},
                    "model_info": {"id": "gemini-deployment", "mode": "batch"},
                }
            ]
        ),
    )


@pytest.mark.asyncio
async def test_a_gemini_file_with_no_file_table_is_held_to_an_estimate_from_the_size_gemini_reports(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    _gemini_proxy_without_a_file_table(monkeypatch)
    described: Final = openai_files.get(f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}").mock(
        return_value=httpx.Response(
            200,
            json={
                "name": _GEMINI_PROVIDER_FILE,
                "uri": f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}",
                "sizeBytes": "352",
                "createTime": "2026-12-25T00:00:00Z",
                "state": "ACTIVE",
            },
        )
    )
    refused_download: Final = openai_files.get(_GEMINI_DOWNLOAD_URL).mock(return_value=httpx.Response(400))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(5),
            cache=DualCache(),
            data={"input_file_id": encode_file_id_with_model(_GEMINI_PROVIDER_FILE, "gemini-batch"), "model": "gemini-batch"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {estimate_batch_entry_tokens(bytes(352))} tokens" in str(refused.value.detail)
    assert described.called
    assert not refused_download.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gemini_status", "refusal_status", "advice"),
    [
        (404, 400, "upload it through LiteLLM again"),
        (429, 503, "Create the batch again once the provider serves the file."),
        (503, 503, "Create the batch again once the provider serves the file."),
    ],
)
async def test_a_gemini_file_gemini_cannot_describe_is_refused_with_the_status_kind_gemini_gave(
    openai_files: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    gemini_status: int,
    refusal_status: int,
    advice: str,
):
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    _gemini_proxy_without_a_file_table(monkeypatch)
    openai_files.get(f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}").mock(
        return_value=httpx.Response(gemini_status, json={"error": {"code": gemini_status, "message": "cannot describe"}})
    )
    file_id: Final = encode_file_id_with_model(_GEMINI_PROVIDER_FILE, "gemini-batch")
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(1_000_000),
            cache=DualCache(),
            data={"input_file_id": file_id, "model": "gemini-batch"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == refusal_status
    assert advice in refused.value.detail


@pytest.mark.asyncio
async def test_a_raw_gemini_upload_is_counted_from_its_upload(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    file_id: Final = f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}"
    summary: Final = _uploaded_gemini_summary()
    refused_download: Final = await _install_gemini_managed_file(
        openai_files, monkeypatch, file_id, summary, model_mappings={"_provider_upload_gemini": file_id}
    )
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = sum(group.input_tokens for group in summary.row_groups)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens - 1),
            cache=DualCache(),
            data={"input_file_id": file_id, "model": "gemini-batch"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {batch_tokens} tokens" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_a_model_routed_gemini_file_is_counted_from_its_upload(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    file_id: Final = encode_file_id_with_model(_GEMINI_PROVIDER_FILE, "gemini-batch")
    summary: Final = _uploaded_gemini_summary()
    refused_download: Final = await _install_gemini_managed_file(openai_files, monkeypatch, file_id, summary)
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = sum(group.input_tokens for group in summary.row_groups)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens - 1),
            cache=DualCache(),
            data={"input_file_id": file_id, "model": "gemini-batch"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {batch_tokens} tokens" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_a_counted_gemini_file_sent_under_an_equivalent_spelling_of_its_id_keeps_its_count(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.litellm_core_utils.file_id_codec import decode_model_from_file_id
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    file_id: Final = encode_file_id_with_model(_GEMINI_PROVIDER_FILE, "gemini-batch")
    respelled_id: Final = encode_file_id_with_model(_GEMINI_PROVIDER_FILE, " gemini-batch")
    summary: Final = _uploaded_gemini_summary()
    refused_download: Final = await _install_gemini_managed_file(openai_files, monkeypatch, file_id, summary)
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = sum(group.input_tokens for group in summary.row_groups)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens - 1),
            cache=DualCache(),
            data={"input_file_id": respelled_id, "model": "gemini-batch"},
            call_type="acreate_batch",
        )

    assert respelled_id != file_id and decode_model_from_file_id(respelled_id) == "gemini-batch"
    assert refused.value.status_code == 429
    assert f"Batch requires {batch_tokens} tokens" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_another_callers_counted_gemini_file_is_denied_before_its_count_is_charged(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    file_id: Final = encode_file_id_with_model(_GEMINI_PROVIDER_FILE, "gemini-batch")
    await _install_gemini_managed_file(openai_files, monkeypatch, file_id, _uploaded_gemini_summary())
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-outsider"),
                user_id="outsider",
                team_id="team-other",
                metadata={"batch_enqueued_token_limit": 5},
            ),
            cache=DualCache(),
            data={"input_file_id": file_id, "model": "gemini-batch"},
            call_type="acreate_batch",
        )

    assert denied.value.status_code == 403
    assert "tokens" not in str(denied.value.detail)


def _rows_jsonl(rows: Sequence[_BatchLine]) -> bytes:
    return "\n".join(json.dumps(row) for row in rows).encode()


@pytest.mark.asyncio
async def test_a_file_with_no_count_is_charged_at_least_one_request_per_row_it_holds(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    rows: Final = _batch_rows(tuple(f"Say hi number {i}" for i in range(8)))
    file_id: Final = _gemini_managed_file_id("uncounted-eight-rows")
    await _install_gemini_managed_file(
        openai_files, monkeypatch, file_id, None, uploaded_bytes=len(_rows_jsonl(rows))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-gemini-rpm"),
                user_id="test-user-regression",
                team_id="team-owner",
                rpm_limit=len(rows) - 1,
            ),
            cache=DualCache(),
            data={"input_file_id": file_id},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert "requests" in str(refused.value.detail)


def _eight_gemini_rows() -> bytes:
    return _rows_jsonl(_batch_rows(tuple(f"Say hi number {i}" for i in range(8))))


async def _status_under_an_output_limit(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, file_id: str, counted: bool, limit_model: str
) -> int | None:
    from litellm.proxy.hooks.batch_input_file_summary import summarize_upload_to_deployment

    content: Final = _eight_gemini_rows()
    summary: Final = (
        summarize_upload_to_deployment(
            {"file": ("rows.jsonl", content, "application/jsonl"), "purpose": "batch"}, _GEMINI_DEPLOYMENT_MODEL
        )
        if counted
        else None
    )
    await _install_gemini_managed_file(openai_files, monkeypatch, file_id, summary, uploaded_bytes=len(content))
    _, _, batch_limiter = _make_limiters()
    try:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-gemini-otpm"),
                user_id="test-user-regression",
                team_id="team-owner",
                metadata={"model_otpm_limit": {limit_model: 10}},
            ),
            cache=DualCache(),
            data={"input_file_id": file_id, "model": "gemini-batch"},
            call_type="acreate_batch",
        )
    except HTTPException as refused:
        return refused.status_code
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_model", ["gemini-batch", _GEMINI_DEPLOYMENT_MODEL], ids=["proxy model", "deployment"])
@pytest.mark.parametrize("file_kind", ["managed", "model-routed"])
async def test_a_size_estimate_meets_the_same_per_model_limits_as_a_counted_copy(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, file_kind: str, limit_model: str
):
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    file_id: Final = (
        _gemini_managed_file_id(f"otpm-{limit_model}")
        if file_kind == "managed"
        else encode_file_id_with_model(_GEMINI_PROVIDER_FILE, "gemini-batch")
    )

    counted: Final = await _status_under_an_output_limit(openai_files, monkeypatch, file_id, True, limit_model)
    estimated: Final = await _status_under_an_output_limit(openai_files, monkeypatch, file_id, False, limit_model)

    assert estimated == counted
    assert estimated in (None, 429)
    assert estimated == 429 or limit_model != _GEMINI_DEPLOYMENT_MODEL


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_model", ["gemini-batch", _GEMINI_DEPLOYMENT_MODEL], ids=["proxy model", "deployment"])
async def test_a_file_uploaded_straight_to_google_is_charged_to_the_batch_model_limits(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, limit_model: str
):
    size: Final = len(_eight_gemini_rows())
    _gemini_proxy_without_a_file_table(monkeypatch)
    openai_files.get(f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}").mock(
        return_value=httpx.Response(
            200, json={"name": _GEMINI_PROVIDER_FILE, "sizeBytes": str(size), "createTime": "2026-12-25T00:00:00Z"}
        )
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-gemini-otpm"), metadata={"model_otpm_limit": {limit_model: 10}}
            ),
            cache=DualCache(),
            data={
                "input_file_id": f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}",
                "model": "gemini-batch",
            },
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert limit_model in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_raw_azure_batch_file_is_read_from_the_provider_the_request_names(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AZURE_API_BASE", "https://batch-provider.openai.azure.test")
    monkeypatch.setenv("AZURE_API_KEY", "azure-test-key")
    rows: Final = _batch_rows(("Hello", "Hi there"))
    content_route: Final = openai_files.get(
        url__startswith="https://batch-provider.openai.azure.test/openai/files/file-azure-raw/content"
    ).mock(return_value=httpx.Response(200, content=_rows_jsonl(rows)))
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = _token_counter_total(rows)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens - 1),
            cache=DualCache(),
            data={"input_file_id": "file-azure-raw", "custom_llm_provider": "azure"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {batch_tokens} tokens" in str(refused.value.detail)
    assert content_route.called


@pytest.mark.asyncio
async def test_the_native_limiter_reads_a_raw_azure_batch_file_from_the_provider_the_request_names(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.hooks.parallel_request_limiter_v3_native import _prepared_batch

    monkeypatch.setenv("AZURE_API_BASE", "https://batch-provider.openai.azure.test")
    monkeypatch.setenv("AZURE_API_KEY", "azure-test-key")
    rows: Final = _batch_rows(("Hello", "Hi there"))
    content_route: Final = openai_files.get(
        url__startswith="https://batch-provider.openai.azure.test/openai/files/file-azure-raw/content"
    ).mock(return_value=httpx.Response(200, content=_rows_jsonl(rows)))
    _, _, batch_limiter = _make_limiters()

    prepared: Final = await _prepared_batch(
        batch_limiter,
        {"input_file_id": "file-azure-raw", "custom_llm_provider": "azure"},
        UserAPIKeyAuth(api_key=hash_token("sk-azure-native"), rpm_limit=100),
    )

    assert isinstance(prepared, Mapping)
    assert prepared["total_tokens"] == _token_counter_total(rows)
    assert content_route.called


def _gpt_batch_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "gpt-batch",
                "litellm_params": {"model": "openai/gpt-5.5-mini", "api_key": "openai-test-key"},
                "model_info": {"id": "gpt-batch-deployment", "mode": "batch"},
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_status", [400, 404])
@pytest.mark.parametrize("routed_by", ["file id", "request model"])
async def test_a_model_list_key_with_no_limit_keeps_its_batch_when_its_deployment_refuses_the_file(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider_status: int, routed_by: str
):
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    monkeypatch.setattr(proxy_server, "llm_router", _gpt_batch_router())
    openai_files.get("https://api.openai.com/v1/files/file-unreadable/content").mock(
        return_value=httpx.Response(provider_status, json={"error": {"message": "cannot serve this file"}})
    )
    _, _, batch_limiter = _make_limiters()
    data: Final = (
        {"input_file_id": encode_file_id_with_model("file-unreadable", "gpt-batch")}
        if routed_by == "file id"
        else {"input_file_id": "file-unreadable", "model": "gpt-batch"}
    )

    admitted: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-model-list"), models=["gpt-4o-mini"]),
        cache=DualCache(),
        data=data,
        call_type="acreate_batch",
    )

    assert admitted is data
    assert "_batch_request_count" not in data


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_status", [429, 500, 503])
async def test_a_model_list_key_with_no_limit_is_refused_when_its_deployment_fails_the_read_for_now(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider_status: int
):
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    monkeypatch.setattr(proxy_server, "llm_router", _gpt_batch_router())
    openai_files.get("https://api.openai.com/v1/files/file-busy/content").mock(
        return_value=httpx.Response(provider_status, json={"error": {"message": "try again later"}})
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-model-list"), models=["gpt-4o-mini"]),
            cache=DualCache(),
            data={"input_file_id": encode_file_id_with_model("file-busy", "gpt-batch")},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "mistral"])
async def test_a_model_list_key_with_no_limit_is_refused_when_a_raw_file_cannot_be_read(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider: str
):
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-test-key")
    openai_files.get(url__regex=r"https://api\.(openai\.com|mistral\.ai)/v1/files/file-raw-unreadable/content.*").mock(
        return_value=httpx.Response(422, json={"error": {"message": "cannot serve this file"}})
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-model-list"), models=["gpt-4o-mini"]),
            cache=DualCache(),
            data={"input_file_id": "file-raw-unreadable", "custom_llm_provider": provider},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert refused.value.detail.startswith("LiteLLM could not read batch input file file-raw-unreadable")


@pytest.mark.asyncio
async def test_a_raw_file_routed_by_a_model_the_proxy_lacks_is_refused_as_an_invalid_model(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=_NEXT_PROXY_DEPLOYMENTS))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-unknown-route"), rpm_limit=100),
            cache=DualCache(),
            data={"input_file_id": "file-raw-upload", "model": "model-not-on-this-proxy"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert "Invalid model name passed in model=model-not-on-this-proxy" in str(refused.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("named_provider", [123, ["azure"]], ids=["number", "list"])
async def test_a_batch_naming_a_provider_that_is_not_a_string_gets_the_endpoint_type_error(
    openai_files: respx.MockRouter, named_provider: object
):
    openai_files.get("https://api.openai.com/v1/files/file-raw-upload/content").mock(
        return_value=httpx.Response(404, json={"error": {"message": "no such file"}})
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-typed-provider"), rpm_limit=100),
            cache=DualCache(),
            data={"input_file_id": "file-raw-upload", "custom_llm_provider": named_provider},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert f"custom_llm_provider must be a string, got {type(named_provider).__name__}" in str(refused.value.detail)


_NEXT_PROXY_FILE: Final = "file-next123"
_NEXT_PROXY_DEPLOYMENTS: Final[list[dict[str, object]]] = [
    {
        "model_name": "chain-alias",
        "litellm_params": {
            "model": "litellm_proxy/gpt-batch",
            "api_base": "https://next-proxy.example",
            "api_key": "next-proxy-key",
        },
        "model_info": {"id": "chain-deployment", "mode": "batch"},
    }
]


def _next_proxy_serves(
    openai_files: respx.MockRouter, content: bytes, serves_content: bool
) -> tuple[respx.Route, respx.Route]:
    described: Final = openai_files.get(url__regex=rf"https://next-proxy\.example.*/files/{_NEXT_PROXY_FILE}$").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": _NEXT_PROXY_FILE,
                "object": "file",
                "bytes": len(content),
                "created_at": 0,
                "filename": "rows.jsonl",
                "purpose": "batch",
                "status": "processed",
            },
        )
    )
    content_read: Final = openai_files.get(
        url__regex=rf"https://next-proxy\.example.*/files/{_NEXT_PROXY_FILE}/content$"
    ).mock(
        return_value=httpx.Response(200, content=content)
        if serves_content
        else httpx.Response(400, json={"error": {"message": "Only GENERATED files can be downloaded."}})
    )
    return described, content_read


@pytest.mark.asyncio
@pytest.mark.parametrize("serves_content", [True, False], ids=["next proxy serves the rows", "next proxy cannot"])
async def test_an_uncounted_file_behind_another_litellm_proxy_is_read_through_it_before_it_is_estimated(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, serves_content: bool
):
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model
    from litellm.proxy.utils import ProxyLogging

    rows: Final = _batch_rows(("Hello", "Hi there"))
    content: Final = _rows_jsonl(rows)
    described, content_read = _next_proxy_serves(openai_files, content, serves_content)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=_NEXT_PROXY_DEPLOYMENTS))
    _, _, batch_limiter = _make_limiters()
    charged: Final = _token_counter_total(rows) if serves_content else estimate_batch_entry_tokens(content)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(charged - 1),
            cache=DualCache(),
            data={"input_file_id": encode_file_id_with_model(_NEXT_PROXY_FILE, "chain-alias"), "model": "chain-alias"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {charged} tokens" in str(refused.value.detail)
    assert content_read.called
    assert described.called is not serves_content


@pytest.mark.asyncio
async def test_rows_read_through_another_litellm_proxy_are_checked_against_the_key_model_list(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model
    from litellm.proxy.utils import ProxyLogging

    forbidden_row: Final = _BatchLine(
        custom_id="request-1",
        method="POST",
        url="/v1/chat/completions",
        body=_BatchBody(model="forbidden-model", messages=(ChatCompletionUserMessage(role="user", content="Hi"),)),
    )
    _next_proxy_serves(openai_files, _rows_jsonl((forbidden_row,)), serves_content=True)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=_NEXT_PROXY_DEPLOYMENTS))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-restricted"), models=["chain-alias"]),
            cache=DualCache(),
            data={"input_file_id": encode_file_id_with_model(_NEXT_PROXY_FILE, "chain-alias"), "model": "chain-alias"},
            call_type="acreate_batch",
        )

    assert denied.value.status_code == 403
    assert "forbidden-model" in str(denied.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("serves_content", [True, False], ids=["next proxy serves the rows", "next proxy cannot"])
async def test_an_uncounted_managed_file_behind_another_litellm_proxy_is_read_before_it_is_estimated(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, serves_content: bool
):
    rows: Final = _batch_rows(("Hello", "Hi there"))
    content: Final = _rows_jsonl(rows)
    _, content_read = _next_proxy_serves(openai_files, content, serves_content)
    file_id: Final = base64.urlsafe_b64encode(
        f"litellm_proxy:application/jsonl;unified_id,chain-{serves_content};target_model_names,chain-alias".encode()
    ).decode()
    await _install_gemini_managed_file(
        openai_files,
        monkeypatch,
        file_id,
        None,
        uploaded_bytes=len(content),
        model_mappings={"chain-deployment": _NEXT_PROXY_FILE},
        model_list=_NEXT_PROXY_DEPLOYMENTS,
    )
    _, _, batch_limiter = _make_limiters()
    charged: Final = _token_counter_total(rows) if serves_content else estimate_batch_entry_tokens(content)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(charged - 1),
            cache=DualCache(),
            data={"input_file_id": file_id},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {charged} tokens" in str(refused.value.detail)
    assert content_read.called


@pytest.mark.asyncio
async def test_a_file_id_naming_a_model_the_proxy_lacks_is_refused_as_an_invalid_model(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=_NEXT_PROXY_DEPLOYMENTS))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-unknown-model"), rpm_limit=100),
            cache=DualCache(),
            data={"input_file_id": encode_file_id_with_model("file-orig", "model-not-on-this-proxy")},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert "Invalid model name passed in model=model-not-on-this-proxy" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_file_its_provider_serves_back_is_still_read_when_the_managed_file_table_is_down(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.proxy import proxy_server
    from litellm.proxy.utils import ProxyLogging

    rows: Final = _batch_rows(("Hello", "Hi there"))
    content_route: Final = _serve_file(openai_files, "file-served-back", rows)
    unreachable_table: Final = MagicMock()
    unreachable_table.db.litellm_managedfiletable.find_first = AsyncMock(side_effect=RuntimeError("database down"))
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.proxy_hook_mapping["managed_files"] = _PROXY_LiteLLMManagedFiles(
        internal_usage_cache=InternalUsageCache(dual_cache=DualCache()), prisma_client=unreachable_table
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(file_id="file-served-back", custom_llm_provider="openai")

    assert content_route.call_count == 1
    assert usage.total_tokens == _token_counter_total(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_status", "refusal_status"), [(400, 400), (404, 400), (429, 503), (500, 503), (503, 503)]
)
async def test_a_batch_whose_input_file_cannot_be_read_is_refused_under_a_limit(
    openai_files: respx.MockRouter, provider_status: int, refusal_status: int
):
    openai_files.get("https://api.openai.com/v1/files/file-unreadable/content").mock(
        return_value=httpx.Response(provider_status, json={"error": {"message": "cannot serve this file"}})
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-unreadable"), rpm_limit=100),
            cache=DualCache(),
            data={"input_file_id": "file-unreadable"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == refusal_status
    assert refused.value.detail.startswith("LiteLLM could not read batch input file file-unreadable")
    assert f"The provider answered {provider_status}." in refused.value.detail
    assert refused.value.detail.endswith(
        "Check that the file still exists at the provider and that this key can use it."
        if refusal_status == 400
        else "Create the batch again once the provider serves the file."
    )


@pytest.mark.asyncio
async def test_a_dropped_connection_during_the_read_is_refused_as_retryable_without_claiming_a_provider_answer(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-test-key")
    openai_files.get(url__startswith="https://api.mistral.ai/v1/files/mistral-file-1/content").mock(
        side_effect=httpx.ConnectError("connection dropped")
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-dropped"), rpm_limit=100),
            cache=DualCache(),
            data={"input_file_id": "mistral-file-1", "custom_llm_provider": "mistral"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 503
    assert "The provider answered" not in refused.value.detail
    assert refused.value.detail.endswith("Create the batch again once the provider serves the file.")


@pytest.mark.asyncio
@pytest.mark.parametrize(("allowed_model", "admitted"), [(_BATCH_MODEL, True), ("some-other-model", False)])
async def test_a_model_list_alone_checks_a_managed_file_against_its_targets_without_reading_it(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, allowed_model: str, admitted: bool
):
    file_id: Final = base64.urlsafe_b64encode(
        f"litellm_proxy:application/jsonl;unified_id,model-list-only;target_model_names,{_BATCH_MODEL}".encode()
    ).decode()
    provider_route, _ = await _install_managed_file_hook(
        openai_files, monkeypatch, _batch_rows(("Hello",)), file_id=file_id
    )
    provider_route.mock(return_value=httpx.Response(503, json={"error": {"message": "files are down"}}))
    _, _, batch_limiter = _make_limiters()
    data: Final = {"input_file_id": file_id}
    hook: Final = batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="test-key-regression",
            user_id="test-user-regression",
            team_id="team-owner",
            models=[allowed_model],
        ),
        cache=DualCache(),
        data=data,
        call_type="acreate_batch",
    )

    if admitted:
        assert await hook is data
    else:
        with pytest.raises(HTTPException) as denied:
            await hook
        assert denied.value.status_code == 403
    assert not provider_route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider_status", "refusal_status"), [(404, 400), (503, 503)])
async def test_a_managed_file_whose_provider_copy_cannot_be_read_is_refused_with_the_provider_status_kind(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider_status: int, refusal_status: int
):
    provider_route, _ = await _install_managed_file_hook(openai_files, monkeypatch, _batch_rows(("Hello",)))
    provider_route.mock(return_value=httpx.Response(provider_status, json={"error": {"message": "no such file"}}))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key="test-key-regression", user_id="test-user-regression", team_id="team-owner", rpm_limit=100
            ),
            cache=DualCache(),
            data=dict(_create_batch_data(_MANAGED_FILE_ID)),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == refusal_status
    assert refused.value.detail.startswith(f"LiteLLM could not read batch input file {_MANAGED_FILE_ID}")


_BATCH_ALIAS: Final = "nano-batch-alias"
_DEPLOYMENT_MODEL: Final = "nano-deployment-model"


def _row_naming(model: str) -> _BatchLine:
    return _BatchLine(
        custom_id=model,
        method="POST",
        url="/v1/chat/completions",
        body=_BatchBody(model=model, messages=(ChatCompletionUserMessage(role="user", content="hi"),)),
    )


def _alias_router(model_group_alias: dict[str, str]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": _BATCH_ALIAS,
                "litellm_params": {
                    "model": f"openai/{_DEPLOYMENT_MODEL}",
                    "api_key": "sk-deployment",
                    "api_base": "https://routed.example/v1",
                },
                "model_info": {"id": "alias-deployment"},
            }
        ],
        model_group_alias=model_group_alias,
    )


@pytest.fixture
def alias_routed_batch(openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> respx.MockRouter:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _alias_router({}))
    return openai_files


def _alias_routing(route: Literal["file id", "body"]) -> dict[str, str]:
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    if route == "file id":
        return {"input_file_id": encode_file_id_with_model("file-abc123", _BATCH_ALIAS)}
    return {"input_file_id": "file-abc123", "model": _BATCH_ALIAS}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["file id", "body"])
async def test_key_granted_only_the_alias_can_batch_rows_naming_its_deployment_model(
    alias_routed_batch: respx.MockRouter, route: Literal["file id", "body"]
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    data: Final = _alias_routing(route)
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=data["input_file_id"],
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
        data=dict(data),
    )

    assert usage.per_model_usage[(_BATCH_ALIAS, _DEPLOYMENT_MODEL)]["request_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("limited_model", [_BATCH_ALIAS, _DEPLOYMENT_MODEL], ids=["alias", "deployment model"])
async def test_alias_routed_rows_naming_the_deployment_model_are_held_to_both_project_quotas(
    alias_routed_batch: respx.MockRouter, limited_model: str
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-batch"),
                models=[_BATCH_ALIAS],
                project_id="project-1",
                project_metadata={"model_itpm_limit": {limited_model: 1}},
            ),
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"project-1:{limited_model}" in str(refused.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limited", "descriptor_key", "entity"),
    [
        ("metadata", "model_per_key_otpm", hash_token("sk-batch")),
        ("team_metadata", "model_per_team_otpm", "team-1"),
    ],
    ids=["key", "team"],
)
async def test_key_and_team_output_limits_size_and_charge_the_output_a_batch_row_may_produce(
    alias_routed_batch: respx.MockRouter, limited: str, descriptor_key: str, entity: str
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()
    otpm_limit: Final = 200

    await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=hash_token("sk-batch"),
            models=[_BATCH_ALIAS],
            team_id="team-1",
            **{limited: {"model_otpm_limit": {_BATCH_ALIAS: otpm_limit}}},
        ),
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )

    charged: Final = await _counter(
        internal_usage_cache, rate_limiter, descriptor_key, f"{entity}:{_BATCH_ALIAS}", "tokens"
    )
    assert charged == no_max_tokens_output_floor(otpm_limit)
    assert charged < no_max_tokens_output_floor(None)


@pytest.mark.asyncio
async def test_a_team_output_limit_the_key_overrides_does_not_shrink_the_output_a_batch_row_may_produce(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()
    key_limit: Final = 400

    await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=hash_token("sk-batch"),
            models=[_BATCH_ALIAS],
            team_id="team-1",
            metadata={"model_otpm_limit": {_BATCH_ALIAS: key_limit}},
            team_metadata={"model_otpm_limit": {_BATCH_ALIAS: 200}},
        ),
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )

    charged: Final = await _counter(
        internal_usage_cache, rate_limiter, "model_per_key_otpm", f"{hash_token('sk-batch')}:{_BATCH_ALIAS}", "tokens"
    )
    assert charged == no_max_tokens_output_floor(key_limit)
    assert charged > no_max_tokens_output_floor(200)
    assert (
        await _counter(internal_usage_cache, rate_limiter, "model_per_team_otpm", f"team-1:{_BATCH_ALIAS}", "tokens")
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [151, "151", 151.9], ids=["integer", "numeric text", "fractional number"])
async def test_a_key_output_limit_is_read_like_python_int_when_sizing_a_batch_row_output(
    alias_routed_batch: respx.MockRouter, configured: object
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()

    await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=hash_token("sk-batch"),
            models=[_BATCH_ALIAS],
            metadata={"model_otpm_limit": {_BATCH_ALIAS: configured}},
        ),
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )

    assert await _counter(
        internal_usage_cache, rate_limiter, "model_per_key_otpm", f"{hash_token('sk-batch')}:{_BATCH_ALIAS}", "tokens"
    ) == no_max_tokens_output_floor(151)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limited", "refusing"),
    [("metadata", "model_per_key_itpm"), ("team_metadata", "model_per_team_itpm")],
    ids=["key", "team"],
)
async def test_a_key_or_team_input_limit_on_a_row_model_alone_gets_the_batch_file_read_and_refused(
    alias_routed_batch: respx.MockRouter, limited: str, refusing: str
):
    file_route: Final = alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-batch"),
                team_id="team-1",
                **{limited: {"model_itpm_limit": {_DEPLOYMENT_MODEL: 1}}},
            ),
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert file_route.call_count == 1
    assert refused.value.status_code == 429
    assert refusing in str(refused.value.detail)
    assert _DEPLOYMENT_MODEL in str(refused.value.detail)


@pytest.mark.asyncio
async def test_key_output_limit_still_refuses_a_batch_the_project_enqueued_token_limit_covers(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    _, _, batch_limiter = _make_limiters()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-batch"),
        models=[_BATCH_ALIAS],
        metadata={"model_otpm_limit": {_BATCH_ALIAS: 1}},
        project_id="project-1",
        project_metadata={"model_batch_enqueued_token_limit": {_BATCH_ALIAS: 1000000}},
    )

    await batch_limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )
    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert "model_per_key_otpm" in str(refused.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("limited", ["metadata", "team_metadata", "project_metadata"], ids=["key", "team", "project"])
async def test_a_batch_refused_by_an_output_limit_names_it_an_otpm_limit(
    alias_routed_batch: respx.MockRouter, limited: str
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    _, _, batch_limiter = _make_limiters()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-batch"),
        models=[_BATCH_ALIAS],
        team_id="team-1",
        project_id="project-1",
        **{limited: {"model_otpm_limit": {_BATCH_ALIAS: 1}}},
    )

    await batch_limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )
    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert "out of 1 OTPM limit" in str(refused.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("limited", ["metadata", "team_metadata", "project_metadata"], ids=["key", "team", "project"])
async def test_a_batch_refused_by_an_input_limit_names_it_an_itpm_limit(
    alias_routed_batch: respx.MockRouter, limited: str
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-batch"),
                models=[_BATCH_ALIAS],
                team_id="team-1",
                project_id="project-1",
                **{limited: {"model_itpm_limit": {_BATCH_ALIAS: 1}}},
            ),
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert "out of 1 ITPM limit" in str(refused.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", ["abc", {_BATCH_ALIAS: None}], ids=["text", "unset limit"])
async def test_malformed_team_output_limit_metadata_leaves_the_key_token_limit_enforced(
    alias_routed_batch: respx.MockRouter, malformed: object
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-batch"),
                models=[_BATCH_ALIAS],
                tpm_limit=1,
                team_id="team-1",
                team_metadata={"model_otpm_limit": malformed},
            ),
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429


@pytest.mark.asyncio
async def test_project_input_limit_without_a_value_still_counts_the_batch(alias_routed_batch: respx.MockRouter):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    _, _, batch_limiter = _make_limiters()

    counted: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=hash_token("sk-batch"),
            project_id="project-1",
            project_metadata={"model_itpm_limit": {_BATCH_ALIAS: None}},
        ),
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )

    assert counted["_batch_token_count"] > 0


@pytest.mark.asyncio
async def test_malformed_project_input_limit_leaves_the_key_daily_token_limit_enforced_under_a_covering_project_limit(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS),))
    )
    _, _, batch_limiter = _make_limiters()

    def key_limited_to(tpd_limit: int) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            api_key=hash_token("sk-batch"),
            models=[_BATCH_ALIAS],
            tpd_limit=tpd_limit,
            project_id="project-1",
            project_metadata={
                "model_batch_enqueued_token_limit": {_BATCH_ALIAS: 1000000},
                "model_itpm_limit": [1],
            },
        )

    admitted: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=key_limited_to(1000000),
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )
    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=key_limited_to(admitted["_batch_token_count"]),
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert "api_key_tpd" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_alias_routed_row_is_charged_once_when_the_alias_and_deployment_model_share_a_quota_group(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _alias_router({_DEPLOYMENT_MODEL: _BATCH_ALIAS}))
    openai_files.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    internal_usage_cache, rate_limiter, batch_limiter = _make_limiters()
    api_key: Final = hash_token("sk-batch")

    await batch_limiter.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=api_key,
            models=[_BATCH_ALIAS],
            tpd_limit=1_000_000,
            project_id="project-1",
            project_metadata={"model_itpm_limit": {_BATCH_ALIAS: 1_000_000}},
        ),
        cache=DualCache(),
        data=dict(_alias_routing("body")),
        call_type="acreate_batch",
    )

    key_tokens: Final = await _counter(internal_usage_cache, rate_limiter, "api_key_tpd", api_key, "tokens")
    project_tokens: Final = await _counter(
        internal_usage_cache, rate_limiter, PROJECT_ITPM_DESCRIPTOR_KEY, f"project-1:{_BATCH_ALIAS}", "tokens"
    )
    assert key_tokens > 0
    assert project_tokens == key_tokens


@pytest.mark.asyncio
async def test_alias_quota_is_charged_every_row_routed_by_it_whichever_name_the_row_uses(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS), _row_naming(_DEPLOYMENT_MODEL)))
    )
    _, _, batch_limiter = _make_limiters()
    data: Final = _alias_routing("body")
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS])
    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=data["input_file_id"], user_api_key_dict=user_api_key_dict, data=dict(data)
    )
    row_tokens: Final = tuple(model_usage["total_tokens"] for model_usage in usage.per_model_usage.values())

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict.model_copy(
                update={
                    "project_id": "project-1",
                    "project_metadata": {"model_itpm_limit": {_BATCH_ALIAS: max(row_tokens) + 1}},
                }
            ),
            cache=DualCache(),
            data=dict(data),
            call_type="acreate_batch",
        )

    assert len(row_tokens) == 2
    assert refused.value.status_code == 429
    assert f"project-1:{_BATCH_ALIAS}. Batch contains {sum(row_tokens)} tokens" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_counter_shared_by_alias_and_deployment_rows_is_held_to_the_stricter_of_their_limits(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _alias_router({_DEPLOYMENT_MODEL: _BATCH_ALIAS}))
    openai_files.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_BATCH_ALIAS), _row_naming(_DEPLOYMENT_MODEL)))
    )
    _, _, batch_limiter = _make_limiters()
    data: Final = _alias_routing("body")
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS])
    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=data["input_file_id"], user_api_key_dict=user_api_key_dict, data=dict(data)
    )
    batch_tokens: Final = sum(model_usage["total_tokens"] for model_usage in usage.per_model_usage.values())

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict.model_copy(
                update={
                    "project_id": "project-1",
                    "project_metadata": {
                        "model_itpm_limit": {_BATCH_ALIAS: batch_tokens * 10, _DEPLOYMENT_MODEL: batch_tokens - 1}
                    },
                }
            ),
            cache=DualCache(),
            data=dict(data),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"project-1:{_BATCH_ALIAS}. Batch contains {batch_tokens} tokens" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_alias_routed_rows_are_held_to_the_enqueued_token_cap_of_the_model_they_name(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as exc:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-batch"),
                models=[_BATCH_ALIAS],
                project_id="project-1",
                project_metadata={"model_batch_enqueued_token_limit": {_DEPLOYMENT_MODEL: 1}},
            ),
            cache=DualCache(),
            data=dict(_alias_routing("body")),
            call_type="acreate_batch",
        )

    assert exc.value.status_code == 429
    assert f"project_model: project-1:{_DEPLOYMENT_MODEL}" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_alias_routed_row_counts_once_toward_an_enqueued_token_cap_its_alias_shares(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _alias_router({_DEPLOYMENT_MODEL: _BATCH_ALIAS}))
    openai_files.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()
    data: Final = _alias_routing("body")
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS])
    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=data["input_file_id"], user_api_key_dict=user_api_key_dict, data=dict(data)
    )

    result: Final = await batch_limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict.model_copy(
            update={
                "project_id": "project-1",
                "project_metadata": {"model_batch_enqueued_token_limit": {_BATCH_ALIAS: usage.total_tokens * 3 // 2}},
            }
        ),
        cache=DualCache(),
        data=dict(data),
        call_type="acreate_batch",
    )

    assert result["input_file_id"] == data["input_file_id"]


@pytest.mark.asyncio
async def test_key_granted_the_alias_cannot_smuggle_another_model_into_the_rows(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL), _row_naming("another-model")))
    )
    data: Final = _alias_routing("body")
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.count_input_file_usage(
            file_id=data["input_file_id"],
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
            data=dict(data),
        )

    assert denied.value.status_code == 403
    assert "another-model" in str(denied.value.detail)


@pytest.mark.asyncio
async def test_key_without_the_alias_cannot_batch_rows_naming_its_deployment_model(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    data: Final = _alias_routing("body")
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.count_input_file_usage(
            file_id=data["input_file_id"],
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=["a-different-model"]),
            data=dict(data),
        )

    assert denied.value.status_code == 403


_RAW_BATCH: Final = MappingProxyType({"input_file_id": "file-abc123"})


@pytest.mark.asyncio
async def test_key_granted_only_the_alias_can_batch_a_raw_file_whose_rows_name_its_deployment_model(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=_RAW_BATCH["input_file_id"],
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
        data=dict(_RAW_BATCH),
    )

    assert usage.per_model_usage[(_BATCH_ALIAS, _DEPLOYMENT_MODEL)]["request_count"] == 1


@pytest.mark.asyncio
async def test_key_granted_only_the_alias_cannot_smuggle_another_model_into_a_raw_file(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL), _row_naming("another-model")))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.count_input_file_usage(
            file_id=_RAW_BATCH["input_file_id"],
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
            data=dict(_RAW_BATCH),
        )

    assert denied.value.status_code == 403
    assert "model=another-model" in str(denied.value.detail)


@pytest.mark.asyncio
async def test_a_raw_file_sent_with_the_callers_own_provider_key_still_runs_on_the_alias_deployment(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        return_value=httpx.Response(200, content=_rows_jsonl((_row_naming(_DEPLOYMENT_MODEL),)))
    )
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=_RAW_BATCH["input_file_id"],
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
        data={**_RAW_BATCH, "api_key": "callers-own-provider-key"},
    )

    assert usage.per_model_usage[(_BATCH_ALIAS, _DEPLOYMENT_MODEL)]["request_count"] == 1


@pytest.mark.asyncio
async def test_a_raw_file_sent_to_the_callers_own_api_base_is_checked_by_the_model_its_rows_name(
    alias_routed_batch: respx.MockRouter,
):
    alias_routed_batch.get("https://callers-own.example/v1/files/file-abc123/content").mock(
        return_value=httpx.Response(200, content=_rows_jsonl((_row_naming(_DEPLOYMENT_MODEL),)))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.count_input_file_usage(
            file_id=_RAW_BATCH["input_file_id"],
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
            data={**_RAW_BATCH, "api_key": "callers-own-provider-key", "api_base": "https://callers-own.example/v1"},
        )

    assert denied.value.status_code == 403
    assert f"model={_DEPLOYMENT_MODEL}" in str(denied.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "named_endpoint",
    [{"litellm_credential_name": "some-stored-credential"}, {"api_base": "https://routed.example/v1"}],
    ids=["stored credential name", "api_base without api_key"],
)
async def test_a_raw_file_whose_request_names_an_endpoint_it_cannot_switch_to_still_runs_on_the_alias_deployment(
    alias_routed_batch: respx.MockRouter, named_endpoint: dict[str, str]
):
    alias_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=_RAW_BATCH["input_file_id"],
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_BATCH_ALIAS]),
        data={**_RAW_BATCH, **named_endpoint},
    )

    assert usage.per_model_usage[(_BATCH_ALIAS, _DEPLOYMENT_MODEL)]["request_count"] == 1


@pytest.fixture
def wildcard_routed_batch(openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> respx.MockRouter:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "openai/*",
                    "litellm_params": {
                        "model": "openai/*",
                        "api_key": "sk-deployment",
                        "api_base": "https://routed.example/v1",
                    },
                    "model_info": {"id": "wildcard-deployment"},
                }
            ]
        ),
    )
    return openai_files


@pytest.mark.asyncio
async def test_a_key_granted_a_provider_wildcard_can_batch_a_raw_file_on_the_wildcard_deployment(
    wildcard_routed_batch: respx.MockRouter,
):
    wildcard_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming(_DEPLOYMENT_MODEL),))
    )
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=_RAW_BATCH["input_file_id"],
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=["openai/*"]),
        data=dict(_RAW_BATCH),
    )

    assert usage.per_model_usage[(f"openai/{_DEPLOYMENT_MODEL}", _DEPLOYMENT_MODEL)]["request_count"] == 1


@pytest.mark.asyncio
async def test_a_key_granted_one_model_behind_a_wildcard_cannot_batch_another_model_through_it(
    wildcard_routed_batch: respx.MockRouter,
):
    wildcard_routed_batch.get(_ROUTED_FILE_URL).mock(
        side_effect=_serve_file_to_the_deployment_key((_row_naming("another-model"),))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.count_input_file_usage(
            file_id=_RAW_BATCH["input_file_id"],
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[f"openai/{_DEPLOYMENT_MODEL}"]),
            data=dict(_RAW_BATCH),
        )

    assert denied.value.status_code == 403
    assert "another-model" in str(denied.value.detail)


@pytest.mark.asyncio
async def test_a_raw_batch_on_a_provider_with_no_usable_credentials_gets_the_providers_own_error(
    monkeypatch: pytest.MonkeyPatch,
):
    for name in ("AZURE_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_AD_TOKEN", "AZURE_OPENAI_AD_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AZURE_API_BASE", "https://batch-provider.openai.azure.test")
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(1),
            cache=DualCache(),
            data={"input_file_id": "file-azure-raw", "custom_llm_provider": "azure"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 500
    assert "Missing credentials" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_managed_file_usage_stays_keyed_by_the_row_model(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    rows: Final = _batch_rows(("Test message for regression",))
    await _install_managed_file_hook(openai_files, monkeypatch, rows)
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id=_MANAGED_FILE_ID,
        custom_llm_provider="openai",
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key", user_id="test-user-regression", team_id="team-owner"),
        data={"input_file_id": _MANAGED_FILE_ID, "model": _MANAGED_DEPLOYMENT_ALIAS},
    )

    assert set(usage.per_model_usage) == {(_BATCH_MODEL,)}


@pytest.mark.asyncio
async def test_batch_routed_by_a_model_missing_from_the_proxy_is_counted_under_the_row_model(
    alias_routed_batch: respx.MockRouter,
):
    _serve_file(alias_routed_batch, "file-abc123", (_row_naming(_DEPLOYMENT_MODEL),))
    _, _, batch_limiter = _make_limiters()

    usage: Final = await batch_limiter.count_input_file_usage(
        file_id="file-abc123",
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-batch"), models=[_DEPLOYMENT_MODEL]),
        data={"input_file_id": "file-abc123", "model": "not-on-this-proxy"},
    )

    assert set(usage.per_model_usage) == {(_DEPLOYMENT_MODEL,)}


@pytest.mark.parametrize(
    ("model", "pool_group"),
    [
        ("openai/gpt-5.5", "openai/*"),
        ("openai/gpt-5.4-nano", "openai/gpt-5.4-nano"),
        ("batch-gpt", "batch-gpt"),
        ("openai/*", "openai/*"),
    ],
    ids=["served only by the wildcard", "a named entry wins", "a named alias", "the wildcard route itself"],
)
def test_a_model_draws_from_the_wildcard_routes_pool_only_when_no_named_entry_serves_it(model, pool_group):
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "sk-wildcard"}},
            {
                "model_name": "openai/gpt-5.4-nano",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "sk-named"},
            },
            {"model_name": "batch-gpt", "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-alias"}},
        ]
    )
    assert batch_pool_group_of(model, str, lambda name: wildcard_route_of(router, name)) == pool_group


def _rows_each_naming_its_own_model(count: int) -> tuple[_BatchLine, ...]:
    return tuple(
        _BatchLine(
            custom_id=f"request-{i}",
            method="POST",
            url="/v1/chat/completions",
            body=_BatchBody(model=f"model-{i}", messages=(ChatCompletionUserMessage(role="user", content="hi"),)),
        )
        for i in range(count)
    )


@pytest.mark.asyncio
async def test_a_served_file_naming_more_models_than_the_cap_is_refused_under_a_limit(openai_files: respx.MockRouter):
    _serve_file(openai_files, "file-many-models", _rows_each_naming_its_own_model(MAX_BATCH_ROW_MODELS + 1))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key-many-models", tpm_limit=10_000_000),
            cache=DualCache(),
            data=dict(_create_batch_data("file-many-models")),
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert f"names more than {MAX_BATCH_ROW_MODELS} different models" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_gemini_file_whose_upload_named_too_many_models_is_refused_under_a_limit(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    file_id: Final = _gemini_managed_file_id("too-many-models")
    refused_download: Final = await _install_gemini_managed_file(
        openai_files, monkeypatch, file_id, BatchInputFileSummary(row_groups=(), too_many_row_models=True)
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(10_000_000),
            cache=DualCache(),
            data={"input_file_id": file_id},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert f"names more than {MAX_BATCH_ROW_MODELS} different models" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_another_callers_gemini_file_sent_under_another_spelling_is_denied_before_it_is_estimated(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorded_id: Final = f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}"
    await _install_gemini_managed_file(
        openai_files,
        monkeypatch,
        recorded_id,
        _uploaded_gemini_summary(),
        model_mappings={"_provider_upload_gemini": recorded_id},
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-outsider"),
                user_id="outsider",
                team_id="team-other",
                metadata={"batch_enqueued_token_limit": 5},
            ),
            cache=DualCache(),
            data={"input_file_id": _GEMINI_PROVIDER_FILE, "custom_llm_provider": "gemini"},
            call_type="acreate_batch",
        )

    assert denied.value.status_code == 403
    assert "tokens" not in str(denied.value.detail)


@pytest.mark.asyncio
async def test_a_model_routed_file_that_cannot_be_read_is_refused_for_the_read_not_the_request_model(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    monkeypatch.setattr(proxy_server, "llm_router", _gpt_batch_router())
    openai_files.get("https://api.openai.com/v1/files/file-gone/content").mock(
        return_value=httpx.Response(404, json={"error": {"message": "No such File object"}})
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-routed-gone"), rpm_limit=100),
            cache=DualCache(),
            data={"input_file_id": encode_file_id_with_model("file-gone", "gpt-batch"), "model": "model-not-here"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert "could not read batch input file" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_the_owners_counted_gemini_file_sent_under_another_spelling_keeps_its_count(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorded_id: Final = f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}"
    summary: Final = _uploaded_gemini_summary()
    refused_download: Final = await _install_gemini_managed_file(
        openai_files, monkeypatch, recorded_id, summary, model_mappings={"_provider_upload_gemini": recorded_id}
    )
    _, _, batch_limiter = _make_limiters()
    batch_tokens: Final = sum(group.input_tokens for group in summary.row_groups)

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(batch_tokens - 1),
            cache=DualCache(),
            data={"input_file_id": _GEMINI_PROVIDER_FILE, "custom_llm_provider": "gemini"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {batch_tokens} tokens" in str(refused.value.detail)
    assert not refused_download.called


@pytest.mark.asyncio
async def test_a_model_list_key_is_refused_a_raw_file_whose_rows_only_a_size_estimate_could_cover(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    _gemini_proxy_without_a_file_table(monkeypatch)
    openai_files.get(f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}").mock(
        return_value=httpx.Response(
            200,
            json={
                "name": _GEMINI_PROVIDER_FILE,
                "uri": f"https://generativelanguage.googleapis.com/v1beta/{_GEMINI_PROVIDER_FILE}",
                "sizeBytes": "352",
                "createTime": "2026-12-25T00:00:00Z",
                "state": "ACTIVE",
            },
        )
    )
    openai_files.get(_GEMINI_DOWNLOAD_URL).mock(return_value=httpx.Response(400))
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-model-list-raw"), models=["gemini-batch"]),
            cache=DualCache(),
            data={"input_file_id": _GEMINI_PROVIDER_FILE, "custom_llm_provider": "gemini"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 400
    assert "could not read batch input file" in str(refused.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("serves_content", [True, False], ids=["next proxy serves the rows", "next proxy cannot"])
async def test_a_counted_file_behind_another_litellm_proxy_is_charged_from_its_read_back_copy_when_served(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, serves_content: bool
):
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    rows: Final = _batch_rows(("Hello", "Hi there"))
    _next_proxy_serves(openai_files, _rows_jsonl(rows), serves_content)
    file_id: Final = encode_file_id_with_model(_NEXT_PROXY_FILE, "chain-alias")
    stored_tokens: Final = 5000
    await _install_gemini_managed_file(
        openai_files,
        monkeypatch,
        file_id,
        BatchInputFileSummary(
            row_groups=(
                BatchInputRowGroup(
                    row_model="gpt-batch",
                    request_count=2,
                    input_tokens=stored_tokens,
                    capped_output_tokens=0,
                    uncapped_outputs=0,
                ),
            )
        ),
        model_mappings={"chain-deployment": _NEXT_PROXY_FILE},
        model_list=_NEXT_PROXY_DEPLOYMENTS,
    )
    _, _, batch_limiter = _make_limiters()
    charged: Final = _token_counter_total(rows) if serves_content else stored_tokens

    with pytest.raises(HTTPException) as refused:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=_caller_with_enqueued_allowance(charged - 1),
            cache=DualCache(),
            data={"input_file_id": file_id, "model": "chain-alias"},
            call_type="acreate_batch",
        )

    assert refused.value.status_code == 429
    assert f"Batch requires {charged} tokens" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_another_callers_raw_file_at_a_provider_that_serves_it_is_denied_before_it_is_read(
    openai_files: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorded_id: Final = "file-owned-openai"
    await _install_gemini_managed_file(
        openai_files,
        monkeypatch,
        recorded_id,
        None,
        model_mappings={"_provider_upload_openai": recorded_id},
    )
    read_at_openai: Final = openai_files.get(f"https://api.openai.com/v1/files/{recorded_id}/content").mock(
        return_value=httpx.Response(200, content=_rows_jsonl(_batch_rows(("Hello",))))
    )
    _, _, batch_limiter = _make_limiters()

    with pytest.raises(HTTPException) as denied:
        await batch_limiter.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-outsider"), user_id="outsider", team_id="team-other", tpm_limit=5
            ),
            cache=DualCache(),
            data={"input_file_id": recorded_id},
            call_type="acreate_batch",
        )

    assert denied.value.status_code == 403
    assert not read_at_openai.called
