"""Regression tests for ordered per-attempt routing evidence across retries and fallbacks (#38142)."""

from __future__ import annotations

import asyncio
import datetime
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.router_utils import routing_attempt_evidence as attempt_evidence_mod
from litellm.router_utils.routing_attempt_evidence import (
    MAX_ROUTING_ATTEMPTS_RETAINED,
    ROUTING_ATTEMPTS_COMPLETE_KEY,
    ROUTING_ATTEMPTS_KEY,
    ROUTING_ATTEMPTS_TOTAL_KEY,
    ROUTING_ATTEMPTS_TRUNCATED_KEY,
    ActiveRoutingAttempt,
    RoutingAttemptLedger,
    extract_response_id,
    sanitize_deployment_id,
    sanitize_provider,
    sanitize_routed_model,
)
from litellm.types.router import RouterRateLimitError
from litellm.types.utils import ModelResponse
from tests.unit.test_router.core.fallbacks_helpers import MESSAGES, complete, complete_sync, headers
from tests.unit.test_router.core.scripted_host import (
    CORE_BUILDERS,
    ScriptedHost,
    completion_response,
    deployment,
    rate_limit,
    server_error,
)


class _RecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.success_slos: Final[list[dict[str, object]]] = []  # mutable-ok: test capture
        self.failure_slos: Final[list[dict[str, object]]] = []  # mutable-ok: test capture
        self.fallback_events: Final[list[tuple[str, dict[str, object]]]] = []  # mutable-ok: test capture

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        slo: Final = kwargs.get("standard_logging_object")
        if isinstance(slo, dict):
            self.success_slos.append(slo)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        slo: Final = kwargs.get("standard_logging_object")
        if isinstance(slo, dict):
            self.success_slos.append(slo)

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        slo: Final = kwargs.get("standard_logging_object")
        if isinstance(slo, dict):
            self.failure_slos.append(slo)

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        slo: Final = kwargs.get("standard_logging_object")
        if isinstance(slo, dict):
            self.failure_slos.append(slo)

    async def log_success_fallback_event(
        self, original_model_group: str, kwargs: dict[str, object], original_exception: Exception
    ) -> None:
        self.fallback_events.append((original_model_group, kwargs))


def _fake_openai_chat_json(response_id: str, model: str = "gpt-4o-mini", content: str = "ok") -> dict[str, object]:
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


# Scenario A: Single successful initial attempt
@pytest.mark.asyncio
async def test_a_single_successful_initial_attempt_records_one_entry(host: ScriptedHost) -> None:
    winning: Final = completion_response(content="ok", model="gpt-4o-mini")
    winning.id = "chatcmpl-single"
    host.answer("openai/gpt-4o-mini", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[deployment("M", "gpt-4o-mini", model_info={"id": "dep-single"})],
        num_retries=0,
    )
    response: Final = await complete(core, "M")
    hidden_params: Final = getattr(response, "_hidden_params", {})
    assert hidden_params[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert hidden_params[ROUTING_ATTEMPTS_TOTAL_KEY] == 1
    attempts: Final = hidden_params[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 1
    entry: Final = attempts[0]
    assert entry["attempt_number"] == 1
    assert entry["attempt_type"] == "initial"
    assert entry["deployment_id"] == "dep-single"
    assert entry["provider"] == "openai"
    assert entry["routed_model"] == "openai/gpt-4o-mini"
    assert entry["model_group"] == "M"
    assert entry["original_model_group"] == "M"
    assert entry["retry_count"] == 0
    assert entry["fallback_depth"] == 0
    assert entry["outcome"] == "success"
    assert entry["error_class"] is None
    assert entry["http_status_code"] is None
    assert entry["response_id"] is None
    assert isinstance(entry["duration_ms"], float)
    assert entry["duration_ms"] >= 0.0


# Scenario B: HTTP 429 followed by successful fallback
@pytest.mark.asyncio
async def test_b_fallback_after_429_preserves_ordered_attempt_evidence(
    host: ScriptedHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    logger: Final = _RecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    err_429: Final = rate_limit(model="gpt-4o-mini", message="rate limited on dep-a")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok from b", model="claude-haiku-4-5")
    winning.id = "chatcmpl-fallback-b"

    host.answer("openai/gpt-4o-mini", err_429)
    host.answer("anthropic/claude-haiku-4-5", winning)

    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            {
                "model_name": "M",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "fake-a"},
                "model_info": {"id": "dep-a"},
            },
            {
                "model_name": "M-fallback",
                "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "fake-b"},
                "model_info": {"id": "dep-b"},
            },
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fallback"]}],
    )

    response: Final = await complete(core, "M")
    hidden_params: Final = getattr(response, "_hidden_params", {})
    assert hidden_params[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert hidden_params[ROUTING_ATTEMPTS_TOTAL_KEY] == 2
    assert hidden_params[ROUTING_ATTEMPTS_COMPLETE_KEY] is True
    attempts: Final = hidden_params[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 2

    first, second = attempts
    assert first["attempt_number"] == 1
    assert first["attempt_type"] == "initial"
    assert first["deployment_id"] == "dep-a"
    assert first["provider"] == "openai"
    assert first["routed_model"] == "openai/gpt-4o-mini"
    assert first["model_group"] == "M"
    assert first["outcome"] == "error"
    assert first["http_status_code"] == 429
    assert first["error_class"] == "RateLimitError"

    assert second["attempt_number"] == 2
    assert second["attempt_type"] == "fallback"
    assert second["deployment_id"] == "dep-b"
    assert second["provider"] == "anthropic"
    assert second["routed_model"] == "anthropic/claude-haiku-4-5"
    assert second["model_group"] == "M-fallback"
    assert second["original_model_group"] == "M"
    assert second["fallback_depth"] == 1
    assert second["outcome"] == "success"
    assert second["http_status_code"] is None
    assert second["response_id"] is None
    assert len(logger.fallback_events) == 1
    assert logger.fallback_events[0][1]["metadata"][ROUTING_ATTEMPTS_KEY] == attempts


# Scenario C: Multiple retries in the same model group
@pytest.mark.asyncio
async def test_c_multiple_retries_in_same_group_preserve_ordered_sequence(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="m1")
    err_429.status_code = 429
    err_500: Final = server_error(model="m1")
    err_500.status_code = 500
    winning: Final = completion_response(content="third time", model="m1")
    winning.id = "chatcmpl-retry-3"
    host.answer("openai/m1", err_429, err_500, winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[deployment("M", "m1", model_info={"id": "dep-m1"})],
        num_retries=2,
        retry_after=0,
    )
    response: Final = await complete(core, "M")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 3
    assert [a["attempt_number"] for a in attempts] == [1, 2, 3]
    assert [a["attempt_type"] for a in attempts] == ["initial", "retry", "retry"]
    assert [a["retry_count"] for a in attempts] == [0, 1, 2]
    assert [a["fallback_depth"] for a in attempts] == [0, 0, 0]
    assert [a["http_status_code"] for a in attempts] == [429, 500, None]
    assert [a["outcome"] for a in attempts] == ["error", "error", "success"]
    assert attempts[2]["response_id"] is None


# Scenario D: Multiple fallback deployments
@pytest.mark.asyncio
async def test_d_multiple_fallback_deployments_record_full_chain(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    err_503: Final = litellm.ServiceUnavailableError(message="down", llm_provider="openai", model="b1")
    err_503.status_code = 503
    winning: Final = completion_response(content="c ok", model="c1")
    winning.id = "chatcmpl-c"
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", err_503)
    host.answer("openai/c1", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb1", "b1", model_info={"id": "dep-b"}),
            deployment("M-fb2", "c1", model_info={"id": "dep-c"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb1", "M-fb2"]}],
    )
    response: Final = await complete(core, "M")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert [a["deployment_id"] for a in attempts] == ["dep-a", "dep-b", "dep-c"]
    assert [a["model_group"] for a in attempts] == ["M", "M-fb1", "M-fb2"]
    assert [a["attempt_type"] for a in attempts] == ["initial", "fallback", "fallback"]
    assert [a["outcome"] for a in attempts] == ["error", "error", "success"]
    assert [a["http_status_code"] for a in attempts] == [429, 503, None]
    assert all(a["original_model_group"] == "M" for a in attempts)


# Scenario E: Retry within a fallback group
@pytest.mark.asyncio
async def test_e_retry_within_fallback_group_sets_both_fallback_depth_and_retry_count(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    err_500: Final = server_error(model="b1")
    err_500.status_code = 500
    winning: Final = completion_response(content="b retry ok", model="b1")
    winning.id = "chatcmpl-b-retried"
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", err_500, winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        model_group_retry_policy={"M": {"RateLimitErrorRetries": 0}, "M-fb": {"InternalServerErrorRetries": 1}},
        fallbacks=[{"M": ["M-fb"]}],
        retry_after=0,
    )
    response: Final = await complete(core, "M")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 3
    a1, a2, a3 = attempts
    assert (a1["attempt_type"], a1["model_group"], a1["retry_count"], a1["fallback_depth"]) == ("initial", "M", 0, 0)
    assert (a2["attempt_type"], a2["model_group"], a2["retry_count"], a2["fallback_depth"]) == (
        "fallback",
        "M-fb",
        0,
        1,
    )
    assert (a3["attempt_type"], a3["model_group"], a3["retry_count"], a3["fallback_depth"]) == ("retry", "M-fb", 1, 1)
    assert [a["outcome"] for a in attempts] == ["error", "error", "success"]


# Scenario F: All upstream attempts exhausted
@pytest.mark.asyncio
async def test_f_exhausted_attempts_retain_complete_evidence_on_request_metadata_and_logging_obj(
    host: ScriptedHost,
) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    err_500: Final = server_error(model="b1")
    err_500.status_code = 500
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", err_500)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    logging_obj: Final = LiteLLMLogging(
        model="M",
        messages=MESSAGES,
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime.now(),
        litellm_call_id="call-exhausted",
        function_id="fn-exhausted",
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    request_metadata: Final[dict[str, object]] = {}
    with pytest.raises(litellm.RateLimitError):
        await complete(
            core,
            "M",
            metadata=request_metadata,
            litellm_logging_obj=logging_obj,
        )
    attempts: Final = request_metadata[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 2
    assert [a["deployment_id"] for a in attempts] == ["dep-a", "dep-b"]
    assert [a["outcome"] for a in attempts] == ["error", "error"]
    assert [a["http_status_code"] for a in attempts] == [429, 500]
    assert request_metadata[ROUTING_ATTEMPTS_TOTAL_KEY] == 2
    assert request_metadata[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert request_metadata[ROUTING_ATTEMPTS_COMPLETE_KEY] is True
    assert logging_obj.model_call_details["litellm_params"]["metadata"][ROUTING_ATTEMPTS_KEY] == attempts


# Scenario G: Alias resolution without fallback
@pytest.mark.asyncio
async def test_g_alias_resolution_is_not_classified_as_fallback(host: ScriptedHost) -> None:
    winning: Final = completion_response(content="aliased", model="real-upstream-model")
    host.answer("openai/real-upstream-model", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[deployment("target-group", "real-upstream-model", model_info={"id": "dep-alias"})],
        model_group_alias={"logical-alias": "target-group"},
        num_retries=0,
    )
    response: Final = await complete(core, "logical-alias")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 1
    assert attempts[0]["attempt_type"] == "initial"
    assert attempts[0]["fallback_depth"] == 0
    assert attempts[0]["retry_count"] == 0
    assert attempts[0]["model_group"] == "target-group"
    assert attempts[0]["original_model_group"] == "logical-alias"


# Scenario H: Normal load balancing without fallback
@pytest.mark.asyncio
async def test_h_load_balancing_between_heterogeneous_deployments_is_initial(host: ScriptedHost) -> None:
    winning: Final = completion_response(content="lb ok", model="gpt-4o")
    host.answer("openai/gpt-4o", winning)
    host.answer("openai/gpt-4o-mini", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "gpt-4o", model_info={"id": "dep-1"}),
            deployment("M", "gpt-4o-mini", model_info={"id": "dep-2"}),
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
    )
    response: Final = await complete(core, "M")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 1
    assert attempts[0]["attempt_type"] == "initial"
    assert attempts[0]["fallback_depth"] == 0
    assert attempts[0]["deployment_id"] in {"dep-1", "dep-2"}

    # Upstream response model differing from requested group alone must not imply fallback.
    served_mismatch: Final = completion_response(content="snapshot", model="gpt-4o-2024-08-06")
    host.answer("openai/gpt-4o-latest", served_mismatch)
    mismatch_core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[deployment("logical-chat", "gpt-4o-latest", model_info={"id": "dep-snapshot"})],
        num_retries=0,
    )
    mismatch_resp: Final = await complete(mismatch_core, "logical-chat")
    mismatch_attempts: Final = getattr(mismatch_resp, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert mismatch_resp.model != "logical-chat"
    assert len(mismatch_attempts) == 1
    assert mismatch_attempts[0]["attempt_type"] == "initial"
    assert mismatch_attempts[0]["fallback_depth"] == 0


# Scenario I: Concurrent asynchronous request isolation
@pytest.mark.asyncio
async def test_i_concurrent_async_requests_do_not_mix_attempt_histories(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    err_429_body: Final = {"error": {"message": "slow rate limit", "type": "rate_limit_error"}}

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content.decode())
        if body["model"] == "slow-a":
            await asyncio.sleep(0.03)
            return httpx.Response(429, json=err_429_body)
        if body["model"] == "slow-fb":
            return httpx.Response(200, json=_fake_openai_chat_json("chatcmpl-slow-fb", model="slow-fb"))
        await asyncio.sleep(0.005)
        return httpx.Response(200, json=_fake_openai_chat_json("chatcmpl-fast", model="fast-ok"))

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=slow_handler)
    router: Final = Router(
        model_list=[
            {
                "model_name": "SlowM",
                "litellm_params": {"model": "openai/slow-a", "api_key": "sk-slow-a"},
                "model_info": {"id": "dep-slow-a"},
            },
            {
                "model_name": "SlowM-fb",
                "litellm_params": {"model": "openai/slow-fb", "api_key": "sk-slow-fb"},
                "model_info": {"id": "dep-slow-fb"},
            },
            {
                "model_name": "FastM",
                "litellm_params": {"model": "openai/fast-ok", "api_key": "sk-fast"},
                "model_info": {"id": "dep-fast"},
            },
        ],
        num_retries=0,
        fallbacks=[{"SlowM": ["SlowM-fb"]}],
    )

    slow_resp, fast_resp = await asyncio.gather(
        router.acompletion(model="SlowM", messages=MESSAGES),
        router.acompletion(model="FastM", messages=MESSAGES),
    )
    slow_attempts: Final = getattr(slow_resp, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    fast_attempts: Final = getattr(fast_resp, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]

    assert [a["deployment_id"] for a in slow_attempts] == ["dep-slow-a", "dep-slow-fb"]
    assert [a["http_status_code"] for a in slow_attempts] == [429, None]
    assert [a["deployment_id"] for a in fast_attempts] == ["dep-fast"]
    assert fast_attempts[0]["response_id"] is None


# Scenario J: Synchronous execution
def test_j_synchronous_execution_preserves_ordered_attempts(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="sync-a")
    err_429.status_code = 429
    winning: Final = completion_response(content="sync ok", model="sync-b")
    winning.id = "chatcmpl-sync-b"
    host.answer("openai/sync-a", err_429)
    host.answer("openai/sync-b", winning)

    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("SyncM", "sync-a", model_info={"id": "dep-sync-a"}),
            deployment("SyncM-fb", "sync-b", model_info={"id": "dep-sync-b"}),
        ],
        num_retries=0,
        fallbacks=[{"SyncM": ["SyncM-fb"]}],
    )
    response: Final = complete_sync(core, "SyncM")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 2
    assert attempts[0]["deployment_id"] == "dep-sync-a"
    assert attempts[0]["outcome"] == "error"
    assert attempts[0]["http_status_code"] == 429
    assert attempts[1]["deployment_id"] == "dep-sync-b"
    assert attempts[1]["outcome"] == "success"
    assert attempts[1]["response_id"] is None


# Scenario K: Missing optional deployment metadata
@pytest.mark.asyncio
async def test_k_missing_optional_fields_remain_none_and_are_never_fabricated(host: ScriptedHost) -> None:
    boom: Final = RuntimeError("unexpected non-http error")
    winning: Final = completion_response(content="ok", model="gpt-4o-mini")
    winning.id = None
    host.answer("openai/m-missing-1", boom)
    host.answer("openai/m-missing-2", winning)

    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            {"model_name": "MissingM", "litellm_params": {"model": "openai/m-missing-1"}},
            {"model_name": "MissingFB", "litellm_params": {"model": "openai/m-missing-2"}},
        ],
        num_retries=0,
        fallbacks=[{"MissingM": ["MissingFB"]}],
    )
    response: Final = await complete(core, "MissingM")
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 2
    first, second = attempts
    assert isinstance(first["deployment_id"], str) and len(first["deployment_id"]) == 64
    assert first["error_class"] == "RuntimeError"
    assert first["http_status_code"] is None
    assert isinstance(second["deployment_id"], str) and len(second["deployment_id"]) == 64
    assert second["http_status_code"] is None
    assert second["response_id"] is None

    ledger: Final = RoutingAttemptLedger()
    unattributed: Final = ledger.start_attempt(
        attempt_type="initial",
        model_group="custom",
        original_model_group="custom",
        deployment_id=None,
        provider=None,
        routed_model=None,
        retry_count=0,
        fallback_depth=0,
    )
    assert unattributed.finalize_error(boom) is True
    snapshot: Final = ledger.snapshot()
    assert snapshot is not None
    assert snapshot[ROUTING_ATTEMPTS_KEY][0]["provider"] is None
    assert snapshot[ROUTING_ATTEMPTS_KEY][0]["deployment_id"] is None
    assert snapshot[ROUTING_ATTEMPTS_KEY][0]["routed_model"] is None
    assert snapshot[ROUTING_ATTEMPTS_KEY][0]["http_status_code"] is None


# Scenario L: Duplicate attempt finalization is prevented
def test_l_duplicate_attempt_finalization_is_idempotent() -> None:
    ledger: Final = RoutingAttemptLedger()
    attempt: Final = ledger.start_attempt(
        attempt_type="initial",
        model_group="M",
        original_model_group="M",
        deployment_id="dep-1",
        provider="openai",
        routed_model="openai/gpt-4o-mini",
        retry_count=0,
        fallback_depth=0,
    )
    resp: Final = completion_response(content="ok", model="gpt-4o-mini")
    resp.id = "chatcmpl-1"
    assert attempt.finalize_success(resp) is True
    assert attempt.finalize_success(resp) is False
    assert attempt.finalize_error(RuntimeError("late")) is False
    assert attempt.finalize_blocked(resp) is False
    assert attempt.discard_cache_hit() is False
    snapshot: Final = ledger.snapshot()
    assert snapshot is not None
    assert snapshot[ROUTING_ATTEMPTS_TOTAL_KEY] == 1
    assert len(snapshot[ROUTING_ATTEMPTS_KEY]) == 1
    assert snapshot[ROUTING_ATTEMPTS_KEY][0]["outcome"] == "success"


# Scenario M: Credential and sensitive-data exclusion
@pytest.mark.asyncio
async def test_m_credentials_prompts_and_raw_error_bodies_are_excluded(host: ScriptedHost) -> None:
    secret_key: Final = "sk-super-secret-token-98765"
    secret_prompt: Final = "TOP_SECRET_USER_PROMPT_PAYLOAD"
    secret_header: Final = "Bearer top-secret-auth-token"
    err: Final = litellm.RateLimitError(
        message=f"Failed with api_key={secret_key} query_secret=abc",
        llm_provider="openai",
        model="gpt-4o-mini",
    )
    err.status_code = 429
    winning: Final = completion_response(content="safe reply", model="gpt-4o-mini")
    host.answer("https://user:pass@secret.example.com/v1?api_key=leak", err)
    host.answer("openai/gpt-4o-mini", winning)

    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            {
                "model_name": "SecM",
                "litellm_params": {
                    "model": "https://user:pass@secret.example.com/v1?api_key=leak",
                    "api_key": secret_key,
                    "custom_llm_provider": "openai",
                },
                "model_info": {"id": "dep-sec-1"},
            },
            {
                "model_name": "SecFB",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": secret_key},
                "model_info": {"id": "dep-sec-2"},
            },
        ],
        num_retries=0,
        fallbacks=[{"SecM": ["SecFB"]}],
    )
    response: Final = await core.acompletion(  # pyright: ignore[reportAttributeAccessIssue]
        model="SecM",
        messages=[{"role": "user", "content": secret_prompt}],
        headers={"Authorization": secret_header},
    )
    serialized: Final = json.dumps(getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY])
    assert secret_key not in serialized
    assert secret_prompt not in serialized
    assert secret_header not in serialized
    assert "user:pass" not in serialized
    assert "api_key=leak" not in serialized
    assert "query_secret" not in serialized


# Scenario N: Bounded attempt history and truncation
def test_n_bounded_attempt_history_preserves_order_flags_truncation_and_winner() -> None:
    ledger: Final = RoutingAttemptLedger(max_retained=5)
    for idx in range(1, 9):
        attempt = ledger.start_attempt(
            attempt_type="initial" if idx == 1 else "retry",
            model_group="M",
            original_model_group="M",
            deployment_id=f"dep-{idx}",
            provider="openai",
            routed_model="openai/gpt-4o-mini",
            retry_count=idx - 1,
            fallback_depth=0,
        )
        if idx < 8:
            attempt.finalize_error(RuntimeError("boom"))
        else:
            win = completion_response(content="winner", model="gpt-4o-mini")
            win.id = "chatcmpl-winner-8"
            attempt.finalize_success(win)
    snapshot: Final = ledger.snapshot()
    assert snapshot is not None
    assert snapshot[ROUTING_ATTEMPTS_TRUNCATED_KEY] is True
    assert snapshot[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
    assert snapshot[ROUTING_ATTEMPTS_TOTAL_KEY] == 8
    retained: Final = snapshot[ROUTING_ATTEMPTS_KEY]
    assert len(retained) == 5
    assert [a["attempt_number"] for a in retained] == [1, 5, 6, 7, 8]
    assert retained[0]["deployment_id"] == "dep-1"
    assert retained[-1]["outcome"] == "success"
    assert retained[-1]["response_id"] is None
    assert MAX_ROUTING_ATTEMPTS_RETAINED == 20

    untruncated: Final = RoutingAttemptLedger(max_retained=5)
    single: Final = untruncated.start_attempt(
        attempt_type="initial",
        model_group="M",
        original_model_group="M",
        deployment_id="dep-ok",
        provider="openai",
        routed_model="openai/gpt-4o-mini",
        retry_count=0,
        fallback_depth=0,
    )
    single.finalize_error(RuntimeError("boom"))
    ok_snapshot: Final = untruncated.snapshot()
    assert ok_snapshot is not None
    assert ok_snapshot[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert ok_snapshot[ROUTING_ATTEMPTS_COMPLETE_KEY] is True


# Scenario O: Existing response metadata compatibility and no new HTTP headers
@pytest.mark.asyncio
async def test_o_existing_headers_and_hidden_params_remain_backward_compatible(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok", model="b1")
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    response: Final = await complete(core, "M")
    additional: Final = headers(response)
    assert additional["x-litellm-model-group"] == "M-fb"
    assert additional["x-litellm-attempted-retries"] == 0
    assert additional["x-litellm-attempted-fallbacks"] == 1
    assert not any("routing" in key.lower() and "attempt" in key.lower() for key in additional)
    assert getattr(response, "_hidden_params", {})["model_id"] == "dep-b"


@pytest.mark.asyncio
async def test_o_aresponses_preserves_caller_metadata_while_recording_litellm_metadata(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok", model="b1")
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    caller_metadata: Final[dict[str, object]] = {"trace": "t-1"}
    response: Final = await core.aresponses(model="M", input="hi", metadata=caller_metadata)
    assert caller_metadata == {"trace": "t-1"}
    assert host.calls[0].kwargs["metadata"] == {"trace": "t-1"}
    assert host.calls[1].kwargs["metadata"] == {"trace": "t-1"}
    litellm_meta: Final = host.calls[1].kwargs["litellm_metadata"]
    assert isinstance(litellm_meta, dict)
    assert len(litellm_meta[ROUTING_ATTEMPTS_KEY]) == 2
    assert len(getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]) == 2


# Scenario P: Cancellation handling
@pytest.mark.asyncio
async def test_p_cancelled_attempt_is_finalized_and_retained_before_propagating(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    started: Final = asyncio.Event()

    async def slow_forever(_request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(5)
        return httpx.Response(200, json=_fake_openai_chat_json("chatcmpl-never"))

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=slow_forever)
    router: Final = Router(
        model_list=[
            {
                "model_name": "M",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-cancel"},
                "model_info": {"id": "dep-cancel"},
            }
        ],
        num_retries=0,
    )
    request_metadata: Final[dict[str, object]] = {}
    task: Final = asyncio.create_task(router.acompletion(model="M", messages=MESSAGES, metadata=request_metadata))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    attempts: Final = request_metadata[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 1
    assert attempts[0]["deployment_id"] == "dep-cancel"
    assert attempts[0]["outcome"] == "cancelled"
    assert attempts[0]["error_class"] == "CancelledError"
    assert attempts[0]["duration_ms"] >= 0.0


# Scenario Q: End-to-end Router fallback callback & metadata propagation
@pytest.mark.asyncio
async def test_q_success_and_failure_callbacks_receive_settled_attempt_evidence(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    logger: Final = _RecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                429,
                json={"error": {"message": "rate limit", "type": "rate_limit_error", "code": "rate_limit"}},
            ),
            httpx.Response(200, json=_fake_openai_chat_json("chatcmpl-real-fb")),
        ]
    )

    router: Final = Router(
        model_list=[
            {
                "model_name": "M",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test-a"},
                "model_info": {"id": "dep-real-a"},
            },
            {
                "model_name": "M-fb",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test-b"},
                "model_info": {"id": "dep-real-b"},
            },
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    request_metadata: Final[dict[str, object]] = {}
    response: Final = await router.acompletion(model="M", messages=MESSAGES, metadata=request_metadata)

    assert route.call_count == 2
    second_req_body: Final = route.calls[1].request.content.decode()
    assert "routing_attempts" not in second_req_body
    assert "dep-real-a" not in second_req_body
    assert "routing_attempts" not in json.dumps(response.model_dump())
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 2
    assert [a["deployment_id"] for a in attempts] == ["dep-real-a", "dep-real-b"]
    assert [a["outcome"] for a in attempts] == ["error", "success"]
    assert attempts[0]["http_status_code"] == 429
    assert attempts[1]["response_id"] is None
    assert request_metadata[ROUTING_ATTEMPTS_KEY] == attempts
    assert len(logger.fallback_events) == 1
    assert logger.fallback_events[0][0] == "M"
    assert logger.fallback_events[0][1]["metadata"][ROUTING_ATTEMPTS_KEY] == attempts


# Scenario Q (sync): End-to-end sync Router metadata visibility + single attempt per execution
def test_q_sync_router_callback_visibility_without_duplicate_records(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(500, json={"error": {"message": "server boom", "type": "server_error"}}),
            httpx.Response(200, json=_fake_openai_chat_json("chatcmpl-sync-fb")),
        ]
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "M",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test-a"},
                "model_info": {"id": "dep-sync-1"},
            },
            {
                "model_name": "M-fb",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test-b"},
                "model_info": {"id": "dep-sync-2"},
            },
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    request_metadata: Final[dict[str, object]] = {}
    response: Final = router.completion(model="M", messages=MESSAGES, metadata=request_metadata)
    attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert len(attempts) == 2
    assert [a["deployment_id"] for a in attempts] == ["dep-sync-1", "dep-sync-2"]
    assert [a["outcome"] for a in attempts] == ["error", "success"]
    assert attempts[0]["http_status_code"] == 500
    assert attempts[1]["response_id"] is None
    assert request_metadata[ROUTING_ATTEMPTS_KEY] == attempts


@pytest.mark.asyncio
async def test_q_exhausted_failure_callback_receives_all_attempt_evidence(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(429, json={"error": {"message": "rate limit", "type": "rate_limit_error"}}),
            httpx.Response(500, json={"error": {"message": "server boom", "type": "server_error"}}),
        ]
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "M",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test-a"},
                "model_info": {"id": "dep-ex-1"},
            },
            {
                "model_name": "M-fb",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test-b"},
                "model_info": {"id": "dep-ex-2"},
            },
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    request_metadata: Final[dict[str, object]] = {}
    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(model="M", messages=MESSAGES, metadata=request_metadata)

    assert [a["deployment_id"] for a in request_metadata[ROUTING_ATTEMPTS_KEY]] == ["dep-ex-1", "dep-ex-2"]
    assert [a["http_status_code"] for a in request_metadata[ROUTING_ATTEMPTS_KEY]] == [429, 500]
    assert [a["outcome"] for a in request_metadata[ROUTING_ATTEMPTS_KEY]] == ["error", "error"]


# Scenario R: Cache hits, pre-execution rejections, and blocked content-policy responses
@pytest.mark.asyncio
async def test_r_cache_hit_and_pre_execution_rejection_and_blocked_semantics(host: ScriptedHost) -> None:
    cached_resp: Final = completion_response(content="from cache", model="gpt-4o-mini")
    cached_resp._hidden_params["cache_hit"] = True
    host.answer("openai/gpt-4o-mini", cached_resp)
    cache_core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[deployment("CacheM", "gpt-4o-mini", model_info={"id": "dep-cache"})],
        num_retries=0,
    )
    cache_meta: Final[dict[str, object]] = {}
    served_cached: Final = await complete(cache_core, "CacheM", metadata=cache_meta)
    assert ROUTING_ATTEMPTS_KEY not in getattr(served_cached, "_hidden_params", {})
    assert ROUTING_ATTEMPTS_KEY not in cache_meta

    refused_core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[deployment("OwnM", "gpt-4o-mini", model_info={"id": "dep-own", "team_id": "team-only"})],
        num_retries=0,
    )
    refused_meta: Final[dict[str, object]] = {}
    with pytest.raises(RouterRateLimitError):
        await complete(refused_core, "OwnM", metadata=refused_meta)
    assert ROUTING_ATTEMPTS_KEY not in refused_meta

    blocked_resp: Final = ModelResponse(
        id="chatcmpl-blocked",
        model="gpt-4o-mini",
        choices=[{"index": 0, "finish_reason": "content_filter", "message": {"role": "assistant", "content": ""}}],
    )
    clean_fb: Final = completion_response(content="clean fallback", model="gpt-4o")
    clean_fb.id = "chatcmpl-clean-fb"
    host.answer("openai/gpt-4o-mini", blocked_resp)
    host.answer("openai/gpt-4o", clean_fb)
    blocked_core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("ModM", "gpt-4o-mini", model_info={"id": "dep-mod"}),
            deployment("SafeFB", "gpt-4o", model_info={"id": "dep-safe"}),
        ],
        num_retries=0,
        content_policy_fallbacks=[{"ModM": ["SafeFB"]}],
    )
    blocked_served: Final = await complete(blocked_core, "ModM")
    attempts: Final = getattr(blocked_served, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    assert [a["outcome"] for a in attempts] == ["blocked", "success"]
    assert [a["deployment_id"] for a in attempts] == ["dep-mod", "dep-safe"]


# Scenario S: Safe identifier contract, path stripping, and malformed input safety
@pytest.mark.asyncio
async def test_s_provider_prefixed_and_malformed_urls_never_leak_or_raise(host: ScriptedHost) -> None:
    assert (
        sanitize_routed_model("openai/https://user:pass@secret.example.com/v1?api_key=leak#frag")
        == "openai/https://secret.example.com"
    )
    assert (
        sanitize_routed_model("https://gateway.example.com/v1/tenants/org-9/tokens/sk-leak/chat")
        == "https://gateway.example.com"
    )
    assert (
        sanitize_routed_model("openai/https://gateway.example.com/v1/key%3Dsupersecret%2Ftoken%23frag")
        == "openai/https://gateway.example.com"
    )
    assert sanitize_routed_model("https://token@host.example.com/v1?key=1#f") == "https://host.example.com"
    assert sanitize_routed_model("https://user%3Apass@secret.example.com/v1") is None
    assert sanitize_routed_model("http://[broken") is None
    assert sanitize_routed_model("openai/http://[broken") is None
    assert sanitize_routed_model("https://secret@") is None
    assert sanitize_routed_model("user:pass@secret.example.com/gpt-4o") is None
    assert sanitize_routed_model("openai/gpt-4o?api_key=leak#frag") is None
    assert sanitize_routed_model("openai/gpt-4o%3Dleak") is None
    assert sanitize_routed_model("http:user:pass@bad.example") is None
    assert sanitize_routed_model("evil/path/https://secret.example.com/v1") is None
    assert sanitize_routed_model("sk-secret/https://gateway.example.com/v1") is None
    assert sanitize_routed_model("sk-live-secret-token") is None
    assert sanitize_routed_model("openai/sk-synthetic-secret") is None
    assert sanitize_routed_model("openai/tok_live_secret") is None
    assert sanitize_routed_model("openai/org/ghp_secret123") is None
    assert sanitize_routed_model("azure/eyJhbGciOiJIUzI1NiJ9") is None
    assert sanitize_routed_model("google/AIzaSySyntheticKey") is None
    assert sanitize_routed_model("openai/gpt-4o-mini") == "openai/gpt-4o-mini"
    assert sanitize_routed_model("together_ai/meta-llama/Llama-3-70B") == "together_ai/meta-llama/Llama-3-70B"

    # Arbitrary provider response IDs are conservatively omitted because allowlist characters cannot exclude tokens.
    assert extract_response_id({"id": "chatcmpl-abc_123.v1"}) is None
    assert extract_response_id({"id": "tok_live_abc123"}) is None
    assert extract_response_id({"id": "ghp_synthetic123"}) is None
    assert extract_response_id({"id": "https://evil.example/id/1"}) is None
    assert extract_response_id({"id": "resp/with/slash"}) is None
    assert extract_response_id({"id": "resp with space"}) is None
    assert extract_response_id({"id": "resp%3D1"}) is None
    assert extract_response_id({"id": "resp\ninject"}) is None
    assert extract_response_id({"id": "sk-secret-id"}) is None
    assert extract_response_id({"id": "Bearer tok"}) is None
    assert extract_response_id({"id": "r" * 129}) is None

    assert sanitize_deployment_id("dep-prefixed") == "dep-prefixed"
    assert sanitize_deployment_id("region/dep-1") == "region/dep-1"
    assert sanitize_deployment_id("region/sk-secret") is None
    assert sanitize_deployment_id("a" * 64) == "a" * 64
    assert sanitize_deployment_id("https://secret.example/dep") is None
    assert sanitize_deployment_id("http:bad/dep") is None
    assert sanitize_deployment_id("dep with space") is None
    assert sanitize_deployment_id("dep?x=1") is None
    assert sanitize_deployment_id("dep%3D1") is None
    assert sanitize_deployment_id("sk-dep-secret") is None
    assert sanitize_deployment_id("Bearer tok") is None
    assert sanitize_deployment_id("d" * 257) is None

    assert sanitize_provider("openai") == "openai"
    assert sanitize_provider("bedrock-converse") == "bedrock-converse"
    assert sanitize_provider("openai/v1") is None
    assert sanitize_provider("https") is None
    assert sanitize_provider("provider?k=v") is None
    assert sanitize_provider("sk-provider") is None

    err: Final = rate_limit(model="prefixed")
    err.status_code = 429
    winning: Final = completion_response(content="ok-unsafe-fallback", model="safe")
    winning.id = "https://secret.example.com/responses/tok%3Dleak"
    prefixed_url: Final = (
        "openai/https://user:pass@secret.example.com/v1/tenants/key%3Dsupersecret/chat?api_key=leak#frag"
    )
    malformed_url: Final = "http://[broken"
    host.answer(prefixed_url, err)
    host.answer(malformed_url, winning)

    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            {
                "model_name": "PrefixedM",
                "litellm_params": {"model": prefixed_url, "custom_llm_provider": "openai"},
                "model_info": {"id": "dep-prefixed"},
            },
            {
                "model_name": "BrokenM",
                "litellm_params": {"model": malformed_url, "custom_llm_provider": "openai/unsafe"},
                "model_info": {"id": "dep-broken"},
            },
        ],
        num_retries=0,
        fallbacks=[{"PrefixedM": ["BrokenM"]}],
    )
    response: Final = await complete(core, "PrefixedM")
    hidden_params: Final = getattr(response, "_hidden_params", {})
    attempts: Final = hidden_params[ROUTING_ATTEMPTS_KEY]
    serialized: Final = json.dumps(attempts)
    assert "user:pass" not in serialized
    assert "api_key=leak" not in serialized
    assert "key%3Dsupersecret" not in serialized
    assert "/v1/tenants" not in serialized
    assert "tok%3Dleak" not in serialized
    assert "openai/unsafe" not in serialized
    assert "#frag" not in serialized
    assert attempts[0]["routed_model"] == "openai/https://secret.example.com"
    assert attempts[0]["deployment_id"] == "dep-prefixed"
    assert attempts[0]["provider"] == "openai"
    assert attempts[1]["routed_model"] is None
    assert attempts[1]["deployment_id"] == "dep-broken"
    assert attempts[1]["provider"] is None
    assert attempts[1]["response_id"] is None
    served_msg: Final = getattr(response.choices[0], "message", None)
    assert getattr(served_msg, "content", None) == "ok-unsafe-fallback"
    assert hidden_params[ROUTING_ATTEMPTS_COMPLETE_KEY] is True


# Scenario T: Observability failures must never interrupt routing and must flag incomplete evidence
@pytest.mark.asyncio
async def test_t_observability_failures_never_interrupt_routing_or_cleanup(
    host: ScriptedHost,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok", model="b1")
    core_ok: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )

    def boom_publish(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("telemetry boom")

    with monkeypatch.context() as mp:
        mp.setattr(RoutingAttemptLedger, "publish_snapshot", boom_publish)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", winning)
        publish_meta: Final[dict[str, object]] = {}
        served: Final = await complete(core_ok, "M", metadata=publish_meta)
        assert isinstance(served, ModelResponse)
        assert getattr(served.choices[0], "message", None) is not None
        served_hidden: Final = getattr(served, "_hidden_params", {})
        assert served_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert served_hidden[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert served_hidden[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert publish_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert publish_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert publish_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None

    def boom_snapshot(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("snapshot telemetry boom")

    with monkeypatch.context() as mp:
        mp.setattr(RoutingAttemptLedger, "_build_snapshot", boom_snapshot)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", winning)
        snap_meta: Final[dict[str, object]] = {}
        served_snap: Final = await complete(core_ok, "M", metadata=snap_meta)
        assert isinstance(served_snap, ModelResponse)
        snap_hidden: Final = getattr(served_snap, "_hidden_params", {})
        assert snap_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert snap_hidden[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert snap_hidden[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert snap_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert snap_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert snap_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None

    def boom_error(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("error telemetry boom")

    with monkeypatch.context() as mp:
        mp.setattr(ActiveRoutingAttempt, "finalize_error", boom_error)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", rate_limit(model="b1"))
        error_meta: Final[dict[str, object]] = {}
        with pytest.raises(litellm.RateLimitError):
            await complete(core_ok, "M", metadata=error_meta)
        assert error_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert error_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert error_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None

    def boom_cancel(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("cancel telemetry boom")

    with monkeypatch.context() as mp:
        mp.setattr(ActiveRoutingAttempt, "finalize_cancelled", boom_cancel)
        host.answer("openai/b1", asyncio.CancelledError())
        cancel_meta: Final[dict[str, object]] = {}
        with pytest.raises(asyncio.CancelledError):
            await complete(core_ok, "M-fb", metadata=cancel_meta)
        assert cancel_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert cancel_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert cancel_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None

    def boom_start(*_args: object, **_kwargs: object) -> ActiveRoutingAttempt:
        raise RuntimeError("start telemetry boom")

    with monkeypatch.context() as mp:
        mp.setattr(RoutingAttemptLedger, "start_attempt", boom_start)
        host.answer("openai/b1", winning)
        start_meta: Final[dict[str, object]] = {}
        served_start_boom: Final = await complete(core_ok, "M-fb", metadata=start_meta)
        assert isinstance(served_start_boom, ModelResponse)
        start_hidden: Final = getattr(served_start_boom, "_hidden_params", {})
        assert start_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert start_hidden[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert start_hidden[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert start_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert start_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert start_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None

    ledger_fail: Final = RoutingAttemptLedger()
    assert ledger_fail.has_evidence is False
    ledger_fail.mark_incomplete()
    assert ledger_fail.has_evidence is True
    assert ledger_fail.is_incomplete is True
    assert ledger_fail.total_count is None
    fail_snap: Final = ledger_fail.snapshot()
    assert fail_snap is not None
    assert fail_snap[ROUTING_ATTEMPTS_KEY] == ()
    assert fail_snap[ROUTING_ATTEMPTS_TOTAL_KEY] is None
    assert fail_snap[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert fail_snap[ROUTING_ATTEMPTS_COMPLETE_KEY] is False


# Scenario U: Snapshot isolation against external mutation
@pytest.mark.asyncio
async def test_u_snapshot_copies_isolate_ledger_and_consumers(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok", model="b1")
    winning.id = "chatcmpl-iso"
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", winning)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    request_metadata: Final[dict[str, object]] = {}
    response: Final = await complete(core, "M", metadata=request_metadata)
    hidden_attempts: Final = getattr(response, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]
    meta_attempts: Final = request_metadata[ROUTING_ATTEMPTS_KEY]
    assert hidden_attempts[0] is not meta_attempts[0]

    hidden_attempts[0]["outcome"] = "tampered"
    hidden_attempts[0]["deployment_id"] = "evil"
    assert meta_attempts[0]["outcome"] == "error"
    assert meta_attempts[0]["deployment_id"] == "dep-a"

    ledger: Final = RoutingAttemptLedger()
    attempt: Final = ledger.start_attempt(
        attempt_type="initial",
        model_group="M",
        original_model_group="M",
        deployment_id="dep-1",
        provider="openai",
        routed_model="openai/gpt-4o-mini",
        retry_count=0,
        fallback_depth=0,
    )
    target_a: Final[dict[str, object]] = {}
    target_b: Final[dict[str, object]] = {}
    attempt.finalize_success(winning)
    ledger.publish_snapshot(metadata_targets=(target_a, target_b))
    a_entries: Final = target_a[ROUTING_ATTEMPTS_KEY]
    b_entries: Final = target_b[ROUTING_ATTEMPTS_KEY]
    assert isinstance(a_entries, tuple) and isinstance(b_entries, tuple)
    a_entries[0]["deployment_id"] = "mutated-a"
    assert b_entries[0]["deployment_id"] == "dep-1"
    snap: Final = ledger.snapshot()
    assert snap is not None
    assert snap[ROUTING_ATTEMPTS_KEY][0]["deployment_id"] == "dep-1"
    assert json.loads(json.dumps(snap))[ROUTING_ATTEMPTS_KEY][0]["deployment_id"] == "dep-1"


# Scenario V: Reused metadata, streaming, zero-attempt requests, and reserved caller keys
@pytest.mark.asyncio
async def test_v_reused_metadata_and_streaming_and_zero_attempt_clear_stale_evidence(host: ScriptedHost) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    win_fb: Final = completion_response(content="fb", model="b1")
    win_fast: Final = completion_response(content="fast", model="c1")
    host.answer("openai/a1", err_429)
    host.answer("openai/b1", win_fb)
    host.answer("openai/c1", win_fast)

    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
            deployment("FastM", "c1", model_info={"id": "dep-fast"}),
            deployment("OwnM", "c1", model_info={"id": "dep-own", "team_id": "team-only"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )

    shared_meta: Final[dict[str, object]] = {"trace": "keep"}
    _ = await complete(core, "M", metadata=shared_meta)
    req1_attempts: Final = shared_meta[ROUTING_ATTEMPTS_KEY]
    assert isinstance(req1_attempts, tuple) and len(req1_attempts) == 2

    _ = await complete(core, "FastM", metadata=shared_meta)
    req2_attempts: Final = shared_meta[ROUTING_ATTEMPTS_KEY]
    assert isinstance(req2_attempts, tuple) and len(req2_attempts) == 1
    assert req2_attempts[0]["deployment_id"] == "dep-fast"
    assert shared_meta["trace"] == "keep"

    async def stream_chunks() -> object:
        yield completion_response(content="chunk", model="c1")

    host.answer("openai/c1", stream_chunks())
    stream_resp: Final = await core.acompletion(model="FastM", messages=MESSAGES, stream=True, metadata=shared_meta)
    chunks: Final = [chunk async for chunk in stream_resp]  # pyright: ignore[reportGeneralTypeIssues]  # mocked async stream iterator
    assert len(chunks) == 1
    assert ROUTING_ATTEMPTS_KEY not in shared_meta
    assert ROUTING_ATTEMPTS_TOTAL_KEY not in shared_meta
    assert ROUTING_ATTEMPTS_TRUNCATED_KEY not in shared_meta
    assert shared_meta["trace"] == "keep"

    host.answer("openai/c1", win_fast)
    _ = await complete(core, "FastM", metadata=shared_meta)
    req3_attempts: Final = shared_meta[ROUTING_ATTEMPTS_KEY]
    assert isinstance(req3_attempts, tuple) and len(req3_attempts) == 1

    with pytest.raises(RouterRateLimitError):
        await complete(core, "OwnM", metadata=shared_meta)
    assert ROUTING_ATTEMPTS_KEY not in shared_meta
    assert ROUTING_ATTEMPTS_TOTAL_KEY not in shared_meta
    assert ROUTING_ATTEMPTS_TRUNCATED_KEY not in shared_meta
    assert shared_meta["trace"] == "keep"

    spoofed_meta: Final[dict[str, object]] = {
        "trace": "caller",
        ROUTING_ATTEMPTS_KEY: [{"fake": True}],
        ROUTING_ATTEMPTS_TOTAL_KEY: 99,
        ROUTING_ATTEMPTS_TRUNCATED_KEY: True,
    }
    resp_aresponses: Final = await core.aresponses(model="FastM", input="hi", metadata=spoofed_meta)
    assert spoofed_meta == {
        "trace": "caller",
        ROUTING_ATTEMPTS_KEY: [{"fake": True}],
        ROUTING_ATTEMPTS_TOTAL_KEY: 99,
        ROUTING_ATTEMPTS_TRUNCATED_KEY: True,
    }
    assert len(getattr(resp_aresponses, "_hidden_params", {})[ROUTING_ATTEMPTS_KEY]) == 1


# Scenario W: Cached responses carrying stale evidence are scrubbed without mutating shared cached objects
@pytest.mark.asyncio
async def test_w_cached_response_with_prior_evidence_is_scrubbed_without_mutating_shared_object(
    host: ScriptedHost,
) -> None:
    stale_snapshot: Final = ({"deployment_id": "stale-dep", "outcome": "error"},)
    shared_cached: Final = completion_response(content="from cache", model="gpt-4o-mini")
    shared_cached._hidden_params["cache_hit"] = True
    shared_cached._hidden_params["model_id"] = "dep-cached"
    shared_cached._hidden_params[ROUTING_ATTEMPTS_KEY] = stale_snapshot
    shared_cached._hidden_params[ROUTING_ATTEMPTS_TOTAL_KEY] = 1
    shared_cached._hidden_params[ROUTING_ATTEMPTS_TRUNCATED_KEY] = False
    shared_cached._hidden_params[ROUTING_ATTEMPTS_COMPLETE_KEY] = False
    original_hidden: Final = shared_cached._hidden_params

    host.answer("openai/gpt-4o-mini", shared_cached)
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("CacheM", "gpt-4o-mini", model_info={"id": "dep-cached"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["CacheM"]}],
    )
    shared_meta: Final[dict[str, object]] = {
        "trace": "cache",
        ROUTING_ATTEMPTS_KEY: stale_snapshot,
        ROUTING_ATTEMPTS_TOTAL_KEY: 1,
        ROUTING_ATTEMPTS_TRUNCATED_KEY: False,
        ROUTING_ATTEMPTS_COMPLETE_KEY: False,
    }
    served_cached: Final = await complete(core, "CacheM", metadata=shared_meta)
    assert served_cached is not shared_cached
    assert getattr(served_cached, "_hidden_params", {})["cache_hit"] is True
    assert getattr(served_cached, "_hidden_params", {})["model_id"] == "dep-cached"
    assert ROUTING_ATTEMPTS_KEY not in getattr(served_cached, "_hidden_params", {})
    assert ROUTING_ATTEMPTS_TOTAL_KEY not in getattr(served_cached, "_hidden_params", {})
    assert ROUTING_ATTEMPTS_TRUNCATED_KEY not in getattr(served_cached, "_hidden_params", {})
    assert ROUTING_ATTEMPTS_COMPLETE_KEY not in getattr(served_cached, "_hidden_params", {})
    assert ROUTING_ATTEMPTS_KEY not in shared_meta
    assert ROUTING_ATTEMPTS_COMPLETE_KEY not in shared_meta
    assert shared_meta["trace"] == "cache"
    assert original_hidden[ROUTING_ATTEMPTS_KEY] == stale_snapshot
    assert original_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is False

    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    host.answer("openai/a1", err_429)
    host.answer("openai/gpt-4o-mini", shared_cached)
    fallback_cached: Final = await complete(core, "M")
    assert fallback_cached is not shared_cached
    fb_hidden: Final = getattr(fallback_cached, "_hidden_params", {})
    fb_attempts: Final = fb_hidden[ROUTING_ATTEMPTS_KEY]
    assert [a["attempt_number"] for a in fb_attempts] == [1]
    assert [a["deployment_id"] for a in fb_attempts] == ["dep-a"]
    assert [a["outcome"] for a in fb_attempts] == ["error"]
    assert fb_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is True
    assert original_hidden[ROUTING_ATTEMPTS_KEY] == stale_snapshot


# Scenario X: Attempt numbering reflects initiation order and cache-hit rollback avoids gaps
def test_x_attempt_numbering_initiation_order_and_cache_rollback() -> None:
    ledger: Final = RoutingAttemptLedger()
    first: Final = ledger.start_attempt(
        attempt_type="initial",
        model_group="M",
        original_model_group="M",
        deployment_id="dep-1",
        provider="openai",
        routed_model="openai/gpt-4o-mini",
        retry_count=0,
        fallback_depth=0,
    )
    assert first.finalize_error(RuntimeError("upstream error")) is True

    cached: Final = ledger.start_attempt(
        attempt_type="retry",
        model_group="M",
        original_model_group="M",
        deployment_id="dep-cache",
        provider="openai",
        routed_model="openai/gpt-4o-mini",
        retry_count=1,
        fallback_depth=0,
    )
    assert cached.discard_cache_hit() is True
    assert cached.discard_cache_hit() is False

    second_upstream: Final = ledger.start_attempt(
        attempt_type="fallback",
        model_group="M-fb",
        original_model_group="M",
        deployment_id="dep-2",
        provider="openai",
        routed_model="openai/gpt-4o",
        retry_count=0,
        fallback_depth=1,
    )
    win: Final = completion_response(content="ok", model="gpt-4o")
    win.id = "chatcmpl-x2"
    assert second_upstream.finalize_success(win) is True

    snapshot: Final = ledger.snapshot()
    assert snapshot is not None
    attempts: Final = snapshot[ROUTING_ATTEMPTS_KEY]
    assert [a["attempt_number"] for a in attempts] == [1, 2]
    assert [a["deployment_id"] for a in attempts] == ["dep-1", "dep-2"]
    assert snapshot[ROUTING_ATTEMPTS_TOTAL_KEY] == 2
    assert snapshot[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert snapshot[ROUTING_ATTEMPTS_COMPLETE_KEY] is True


# Scenario Y: Internal publication/cloning helper failures cannot yield false completeness
@pytest.mark.asyncio
async def test_y_internal_helper_publication_and_cached_clone_failures_prevent_false_completeness(
    host: ScriptedHost,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok", model="b1")
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )

    real_set_hidden_param: Final = attempt_evidence_mod.set_hidden_param

    def fail_on_total_write(model_response: object, param: str, value: object) -> None:
        if param == ROUTING_ATTEMPTS_TOTAL_KEY and value is not None:
            raise RuntimeError("partial response hidden_param boom")
        real_set_hidden_param(model_response, param, value)

    with monkeypatch.context() as mp:
        mp.setattr(attempt_evidence_mod, "set_hidden_param", fail_on_total_write)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", winning)
        partial_meta: Final[dict[str, object]] = {}
        served_partial: Final = await complete(core, "M", metadata=partial_meta)
        partial_hidden: Final = getattr(served_partial, "_hidden_params", {})
        assert partial_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert partial_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert partial_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert partial_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert partial_hidden[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert partial_hidden[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False

    def always_fail_set_hidden_param(_model_response: object, _param: str, _value: object) -> None:
        raise RuntimeError("hidden_param write boom")

    with monkeypatch.context() as mp:
        mp.setattr(attempt_evidence_mod, "set_hidden_param", always_fail_set_hidden_param)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", winning)
        resp_fail_meta: Final[dict[str, object]] = {}
        served_resp_fail: Final = await complete(core, "M", metadata=resp_fail_meta)
        assert isinstance(served_resp_fail, ModelResponse)
        assert resp_fail_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert resp_fail_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert resp_fail_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False

        direct_ledger: Final = RoutingAttemptLedger()
        direct_attempt: Final = direct_ledger.start_attempt(
            attempt_type="initial",
            model_group="M",
            original_model_group="M",
            deployment_id="dep-direct",
            provider="openai",
            routed_model="openai/b1",
            retry_count=0,
            fallback_depth=0,
        )
        assert direct_attempt.finalize_error(RuntimeError("upstream err")) is True
        direct_meta: Final[dict[str, object]] = {}
        with pytest.raises(RuntimeError, match="hidden_param write boom"):
            direct_ledger.publish_snapshot(response=winning, metadata_targets=(direct_meta,))
        assert direct_ledger.is_incomplete is True
        assert direct_ledger.total_count is None

    real_write_meta: Final = attempt_evidence_mod._write_snapshot_to_metadata
    write_counter: Final[list[int]] = [0]

    def fail_on_second_target(bucket: object, snapshot: object) -> None:
        write_counter[0] += 1
        if write_counter[0] >= 2 and snapshot["routing_attempts_complete"] is True:  # pyright: ignore[reportIndexIssue]  # test stub
            raise RuntimeError("metadata target write boom")
        real_write_meta(bucket, snapshot)  # pyright: ignore[reportArgumentType]  # test stub

    with monkeypatch.context() as mp:
        mp.setattr(attempt_evidence_mod, "_write_snapshot_to_metadata", fail_on_second_target)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", winning)
        second_meta: Final[dict[str, object]] = {}
        served_meta_fail: Final = await complete(core, "M", metadata=second_meta)
        assert isinstance(served_meta_fail, ModelResponse)
        assert second_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert second_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert second_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False

        host.answer("openai/a1", err_429)
        host.answer("openai/b1", rate_limit(model="b1"))
        exhausted_meta: Final[dict[str, object]] = {}
        with pytest.raises(litellm.RateLimitError):
            await complete(core, "M", metadata=exhausted_meta)
        assert exhausted_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert exhausted_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None

    stale_snapshot: Final = ({"deployment_id": "stale-dep", "outcome": "error"},)
    shared_cached: Final = completion_response(content="cached ok", model="gpt-4o-mini")
    shared_cached._hidden_params["cache_hit"] = True
    shared_cached._hidden_params[ROUTING_ATTEMPTS_KEY] = stale_snapshot
    cache_core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("CacheM", "gpt-4o-mini", model_info={"id": "dep-cache"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["CacheM"]}],
    )

    def boom_clone(_response: object) -> object:
        raise RuntimeError("cached clone boom")

    with monkeypatch.context() as mp:
        mp.setattr(attempt_evidence_mod, "_shallow_clone_response", boom_clone)
        host.answer("openai/a1", err_429)
        host.answer("openai/gpt-4o-mini", shared_cached)
        clone_fail_meta: Final[dict[str, object]] = {}
        served_cached_fail: Final = await complete(cache_core, "M", metadata=clone_fail_meta)
        assert served_cached_fail is shared_cached
        assert shared_cached._hidden_params[ROUTING_ATTEMPTS_KEY] == stale_snapshot
        assert ROUTING_ATTEMPTS_COMPLETE_KEY not in shared_cached._hidden_params
        assert clone_fail_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert clone_fail_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert clone_fail_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False


# Scenario Z: Record-cloning failures mark ledger incomplete without false truncation
@pytest.mark.asyncio
async def test_z_record_cloning_failure_marks_incomplete_without_false_truncation(
    host: ScriptedHost,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_clone_record: Final = attempt_evidence_mod._clone_record
    ledger: Final = RoutingAttemptLedger()
    first: Final = ledger.start_attempt(
        attempt_type="initial",
        model_group="M",
        original_model_group="M",
        deployment_id="dep-1",
        provider="openai",
        routed_model="openai/a1",
        retry_count=0,
        fallback_depth=0,
    )
    assert first.finalize_error(RuntimeError("upstream 429")) is True

    def fail_clone_record(_record: object) -> object:
        raise RuntimeError("clone record boom")

    with monkeypatch.context() as mp:
        mp.setattr(attempt_evidence_mod, "_clone_record", fail_clone_record)
        second: Final = ledger.start_attempt(
            attempt_type="fallback",
            model_group="M-fb",
            original_model_group="M",
            deployment_id="dep-2",
            provider="openai",
            routed_model="openai/b1",
            retry_count=0,
            fallback_depth=1,
        )
        with pytest.raises(RuntimeError, match="clone record boom"):
            second.finalize_success(completion_response(content="ok", model="b1"))
        assert ledger.is_truncated is False
        assert ledger.is_incomplete is True
        assert ledger.total_count is None

    unit_snap: Final = ledger.snapshot()
    assert unit_snap is not None
    assert unit_snap[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
    assert unit_snap[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
    assert unit_snap[ROUTING_ATTEMPTS_TOTAL_KEY] is None
    assert len(unit_snap[ROUTING_ATTEMPTS_KEY]) == 1
    assert unit_snap[ROUTING_ATTEMPTS_KEY][0]["deployment_id"] == "dep-1"

    def fail_success_clone(record: object) -> object:
        if isinstance(record, dict) and record.get("outcome") == "success":
            raise RuntimeError("success record clone boom")
        return real_clone_record(record)  # pyright: ignore[reportArgumentType]  # test stub

    err_429: Final = rate_limit(model="a1")
    err_429.status_code = 429
    winning: Final = completion_response(content="ok", model="b1")
    core: Final = CORE_BUILDERS["rust"](
        host,
        model_list=[
            deployment("M", "a1", model_info={"id": "dep-a"}),
            deployment("M-fb", "b1", model_info={"id": "dep-b"}),
        ],
        num_retries=0,
        fallbacks=[{"M": ["M-fb"]}],
    )
    with monkeypatch.context() as mp:
        mp.setattr(attempt_evidence_mod, "_clone_record", fail_success_clone)
        host.answer("openai/a1", err_429)
        host.answer("openai/b1", winning)
        clone_meta: Final[dict[str, object]] = {}
        served: Final = await complete(core, "M", metadata=clone_meta)
        assert isinstance(served, ModelResponse)
        served_hidden: Final = getattr(served, "_hidden_params", {})
        assert clone_meta[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert clone_meta[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert clone_meta[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert served_hidden[ROUTING_ATTEMPTS_TRUNCATED_KEY] is False
        assert served_hidden[ROUTING_ATTEMPTS_COMPLETE_KEY] is False
        assert served_hidden[ROUTING_ATTEMPTS_TOTAL_KEY] is None
        assert [a["deployment_id"] for a in served_hidden[ROUTING_ATTEMPTS_KEY]] == ["dep-a"]
