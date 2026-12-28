from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import respx
from fastapi import HTTPException

import litellm
from litellm.caching.caching import DualCache
from litellm.exceptions import (
    BlockedPiiEntityError,
    BudgetExceededError,
    GuardrailRaisedException,
    ModifyResponseException,
)
from litellm.llms.anthropic.messages.caller_model_checks import CallerModelVerdict
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
from litellm.proxy.common_utils.rerank_shortlist import (
    Reranker,
    RerankFailed,
    RerankScore,
    caller_model_gate,
    proxy_rerank_route,
    rerank_order,
    router_reranker,
)
from litellm.types.rerank import RerankResponse

CALLER: Final = UserAPIKeyAuth(api_key="hashed-caller-key", team_id="team-1", user_id="user-1")
QUERY: Final = "convert dollars to euros"
DOCUMENTS: Final = ("weather-forecast", "treasury-get_rates", "calendar-create_event")


class FakeReranker:
    def __init__(self, scores: Sequence[RerankScore] = (), error: Exception | None = None) -> None:
        self.scores: Final = tuple(scores)
        self.error: Final = error
        self.calls: list[tuple[str, tuple[str, ...]]] = []  # mutable-ok: test spy recording rerank inputs

    async def __call__(self, query: str, documents: Sequence[str]) -> Sequence[RerankScore]:
        self.calls.append((query, tuple(documents)))
        if self.error is not None:
            raise self.error
        return self.scores


async def _allow_every_model(model: str) -> CallerModelVerdict:
    return "allowed"


def _allowed_reranker(route: AsyncMock, caller: UserAPIKeyAuth, key_limits: MagicMock) -> Reranker:
    return router_reranker(route, _allow_every_model, "rerank-2.5", caller, key_limits, {}, {})


def _key_limits(pre_call: Callable[..., object] | Exception) -> MagicMock:
    limits = MagicMock()
    limits.pre_call_hook = AsyncMock(side_effect=pre_call)
    limits.post_call_failure_hook = AsyncMock(return_value=None)
    return limits


def _pass_through_key_limits() -> MagicMock:
    return _key_limits(lambda user_api_key_dict, data, call_type: data)


def _rerank_route(scores: Sequence[float] = (0.1, 0.9, 0.4)) -> AsyncMock:
    return AsyncMock(
        side_effect=lambda request: RerankResponse(
            id="rerank-1",
            results=[{"index": index, "relevance_score": score} for index, score in enumerate(scores)],
        )
    )


@pytest.mark.asyncio
async def test_scores_come_back_best_first_with_ties_in_document_order() -> None:
    reranker = FakeReranker(scores=(RerankScore(0, 0.5), RerankScore(1, 0.9), RerankScore(2, 0.5)))

    assert await rerank_order(QUERY, DOCUMENTS, reranker) == (
        RerankScore(1, 0.9),
        RerankScore(0, 0.5),
        RerankScore(2, 0.5),
    )
    assert reranker.calls == [(QUERY, DOCUMENTS)]


@pytest.mark.asyncio
async def test_scores_outside_zero_to_one_are_accepted() -> None:
    reranker = FakeReranker(scores=(RerankScore(0, -3.5), RerankScore(1, 7.25), RerankScore(2, 0.0)))

    assert await rerank_order(QUERY, DOCUMENTS, reranker) == (
        RerankScore(1, 7.25),
        RerankScore(2, 0.0),
        RerankScore(0, -3.5),
    )


@pytest.mark.parametrize(
    ("scores", "reason"),
    (
        (
            (RerankScore(0, 0.9), RerankScore(0, 0.8), RerankScore(2, 0.1)),
            "rerank model did not score each of the 3 documents exactly once",
        ),
        (
            (RerankScore(0, 0.9), RerankScore(1, 0.8), RerankScore(3, 0.1)),
            "rerank model did not score each of the 3 documents exactly once",
        ),
        (
            (RerankScore(-1, 0.9), RerankScore(1, 0.8), RerankScore(2, 0.1)),
            "rerank model did not score each of the 3 documents exactly once",
        ),
        (
            (RerankScore(0, 0.9), RerankScore(1, 0.8)),
            "rerank model did not score each of the 3 documents exactly once",
        ),
        (
            (RerankScore(0, 0.9), RerankScore(1, 0.8), RerankScore(2, 0.1), RerankScore(2, 0.1)),
            "rerank model did not score each of the 3 documents exactly once",
        ),
        (
            (RerankScore(0, math.nan), RerankScore(1, 0.8), RerankScore(2, 0.1)),
            "rerank model returned a score that is not a finite number",
        ),
        (
            (RerankScore(0, 0.9), RerankScore(1, math.inf), RerankScore(2, 0.1)),
            "rerank model returned a score that is not a finite number",
        ),
    ),
    ids=("duplicate-index", "index-equal-to-length", "negative-index", "missing", "extra", "nan", "infinity"),
)
@pytest.mark.asyncio
async def test_an_invalid_answer_is_a_failure(scores: tuple[RerankScore, ...], reason: str) -> None:
    assert await rerank_order(QUERY, DOCUMENTS, FakeReranker(scores=scores)) == RerankFailed(reason=reason)


@pytest.mark.parametrize(
    "error",
    (
        litellm.Timeout(message="rerank timed out", model="rerank-2.5", llm_provider="voyage"),
        litellm.APIConnectionError(message="provider unreachable", model="rerank-2.5", llm_provider="voyage"),
        BudgetExceededError(current_cost=2.0, max_budget=1.0, message="budget exceeded"),
        ValueError("response body did not parse"),
        ProxyRateLimitError(detail="rpm exceeded"),
        HTTPException(status_code=400, detail="blocked by guardrail"),
        ModifyResponseException(message="blocked by bedrock", model="rerank-2.5", request_data={}),
        GuardrailRaisedException(guardrail_name="generic-api", message="the word chargeback is not allowed"),
        BlockedPiiEntityError(entity_type="CREDIT_CARD", guardrail_name="presidio"),
        Exception("Generic Guardrail API failed: Cannot connect to host"),
    ),
    ids=(
        "timeout",
        "provider-error",
        "budget",
        "unparseable-body",
        "rate-limit",
        "guardrail",
        "guardrail-reply",
        "guardrail-violation",
        "pii-block",
        "guardrail-unreachable",
    ),
)
@pytest.mark.asyncio
async def test_a_failed_call_is_a_failure(error: Exception) -> None:
    outcome: Final = await rerank_order(QUERY, DOCUMENTS, FakeReranker(error=error))

    assert outcome == RerankFailed(reason=f"rerank call failed: {error}")


@pytest.mark.asyncio
async def test_router_reranker_asks_for_every_document_and_attributes_spend_to_the_caller() -> None:
    route = _rerank_route()
    key_limits = _pass_through_key_limits()

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, CALLER, key_limits))

    assert outcome == (RerankScore(1, 0.9), RerankScore(2, 0.4), RerankScore(0, 0.1))
    sent: Final = route.await_args.args[0]
    assert sent["model"] == "rerank-2.5"
    assert sent["query"] == QUERY
    assert sent["documents"] == list(DOCUMENTS)
    assert sent["top_n"] == 3
    assert sent["metadata"]["user_api_key"] == "hashed-caller-key"
    assert sent["metadata"]["user_api_key_team_id"] == "team-1"
    assert sent["metadata"]["user_api_key_user_id"] == "user-1"
    checked: Final = key_limits.pre_call_hook.await_args.kwargs
    assert checked["user_api_key_dict"] is CALLER
    assert checked["call_type"] == "arerank"
    assert checked["data"]["model"] == "rerank-2.5"
    assert checked["data"]["query"] == QUERY
    assert checked["data"]["documents"] == list(DOCUMENTS)
    key_limits.post_call_failure_hook.assert_not_awaited()


GUARDRAIL_BLOCK: Final = HTTPException(status_code=400, detail="blocked by guardrail")
GUARDRAIL_REPLY: Final = ModifyResponseException(message="blocked by bedrock", model="rerank-2.5", request_data={})
PROVIDER_DOWN: Final = litellm.APIConnectionError(
    message="provider unreachable", model="rerank-2.5", llm_provider="voyage"
)


@pytest.mark.parametrize(
    ("pre_call", "route", "error"),
    (
        (GUARDRAIL_BLOCK, _rerank_route(), GUARDRAIL_BLOCK),
        (GUARDRAIL_REPLY, _rerank_route(), GUARDRAIL_REPLY),
        (lambda user_api_key_dict, data, call_type: data, AsyncMock(side_effect=PROVIDER_DOWN), PROVIDER_DOWN),
    ),
    ids=("guardrail-block", "guardrail-reply", "provider-error"),
)
@pytest.mark.asyncio
async def test_a_failed_rerank_call_runs_the_proxy_failure_hooks_like_rerank_so_its_rate_limit_slot_is_freed(
    pre_call: Callable[..., object] | Exception, route: AsyncMock, error: Exception
) -> None:
    key_limits = _key_limits(pre_call)

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, CALLER, key_limits))

    assert outcome == RerankFailed(reason=f"rerank call failed: {error}")
    key_limits.post_call_failure_hook.assert_awaited_once()
    reported: Final = key_limits.post_call_failure_hook.await_args.kwargs
    assert reported["original_exception"] is error
    assert reported["user_api_key_dict"] is CALLER
    assert reported["request_data"]["model"] == "rerank-2.5"
    assert reported["dispatched_call_type"] == "arerank"


@pytest.mark.asyncio
async def test_a_provider_failure_after_a_guardrail_masked_the_query_logs_the_masked_request() -> None:
    masked: Final = {"model": "rerank-2.5", "query": "[MASKED]", "documents": list(DOCUMENTS), "metadata": {}}
    key_limits = _key_limits(lambda user_api_key_dict, data, call_type: masked)

    await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(AsyncMock(side_effect=PROVIDER_DOWN), CALLER, key_limits))

    assert key_limits.post_call_failure_hook.await_args.kwargs["request_data"] == masked


@pytest.mark.asyncio
async def test_a_rerank_provider_slower_than_the_timeout_keeps_the_base_order_without_waiting_for_it() -> None:
    async def never_answers(request: Mapping[str, object]) -> object:
        await asyncio.sleep(60)
        return None

    key_limits = _pass_through_key_limits()
    reranker: Final = router_reranker(
        never_answers, _allow_every_model, "rerank-2.5", CALLER, key_limits, {}, {}, timeout_seconds=0.05
    )

    outcome: Final = await asyncio.wait_for(rerank_order(QUERY, DOCUMENTS, reranker), timeout=5)

    assert outcome == RerankFailed(reason="rerank call failed: TimeoutError")
    assert isinstance(key_limits.post_call_failure_hook.await_args.kwargs["original_exception"], asyncio.TimeoutError)


async def _hang(*args: object, **kwargs: object) -> CallerModelVerdict:
    await asyncio.sleep(60)
    return "allowed"


@pytest.mark.parametrize(
    ("caller_gate", "pre_call", "failure_reported"),
    (
        (_hang, lambda user_api_key_dict, data, call_type: data, False),
        (_allow_every_model, _hang, True),
    ),
    ids=("caller-checks", "guardrail"),
)
@pytest.mark.asyncio
async def test_a_hanging_check_before_the_provider_call_keeps_the_base_order_within_the_timeout(
    caller_gate: Callable[[str], Awaitable[CallerModelVerdict]],
    pre_call: Callable[..., object],
    failure_reported: bool,
) -> None:
    key_limits = _key_limits(pre_call)
    route = _rerank_route()
    reranker: Final = router_reranker(
        route, caller_gate, "rerank-2.5", CALLER, key_limits, {}, {}, timeout_seconds=0.05
    )

    outcome: Final = await asyncio.wait_for(rerank_order(QUERY, DOCUMENTS, reranker), timeout=5)

    assert outcome == RerankFailed(reason="rerank call failed: TimeoutError")
    route.assert_not_awaited()
    assert key_limits.post_call_failure_hook.await_count == int(failure_reported)


@pytest.mark.asyncio
async def test_a_search_cancelled_mid_rerank_still_frees_the_rate_limit_slot() -> None:
    hook_started = asyncio.Event()
    hook_finished = asyncio.Event()

    async def slow_failure_hook(**kwargs: object) -> None:
        hook_started.set()
        await asyncio.sleep(0.05)
        hook_finished.set()

    provider_called = asyncio.Event()

    async def never_answers(request: Mapping[str, object]) -> object:
        provider_called.set()
        await asyncio.sleep(60)
        return None

    key_limits = _pass_through_key_limits()
    key_limits.post_call_failure_hook = AsyncMock(side_effect=slow_failure_hook)
    search: Final = asyncio.ensure_future(
        rerank_order(QUERY, DOCUMENTS, _allowed_reranker(AsyncMock(side_effect=never_answers), CALLER, key_limits))
    )
    await asyncio.wait_for(provider_called.wait(), timeout=5)

    search.cancel()
    await asyncio.wait_for(hook_started.wait(), timeout=5)
    search.cancel()
    with pytest.raises(asyncio.CancelledError):
        await search
    await asyncio.wait_for(hook_finished.wait(), timeout=5)

    reported: Final = key_limits.post_call_failure_hook.await_args.kwargs
    assert reported["original_exception"].status_code == 499
    assert reported["user_api_key_dict"] is CALLER
    assert reported["dispatched_call_type"] == "arerank"


RATE_LIMIT_SLOT: Final[ContextVar[str | None]] = ContextVar("test_rerank_rate_limit_slot", default=None)


def _take_slot_then(outcome: Callable[[Mapping[str, object]], object]) -> Callable[..., object]:
    def pre_call(user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str) -> object:
        RATE_LIMIT_SLOT.set("slot-1")
        return outcome(data)

    return pre_call


def _raise(error: Exception) -> Callable[[Mapping[str, object]], object]:
    def fail(data: Mapping[str, object]) -> object:
        raise error

    return fail


@pytest.mark.parametrize(
    "outcome", (_raise(GUARDRAIL_BLOCK), lambda data: data), ids=("guardrail-block", "provider-error")
)
@pytest.mark.asyncio
async def test_the_failure_hook_sees_the_rate_limit_slot_the_pre_call_hook_took(
    outcome: Callable[[Mapping[str, object]], object],
) -> None:
    slot_seen = MagicMock()
    key_limits = _key_limits(_take_slot_then(outcome))
    key_limits.post_call_failure_hook = AsyncMock(side_effect=lambda **kwargs: slot_seen(RATE_LIMIT_SLOT.get()))

    async def route(request: Mapping[str, object]) -> object:
        slot_seen(RATE_LIMIT_SLOT.get())
        raise PROVIDER_DOWN

    await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(AsyncMock(side_effect=route), CALLER, key_limits))

    assert {call.args for call in slot_seen.call_args_list} == {("slot-1",)}


@pytest.mark.asyncio
async def test_the_key_and_team_logging_settings_reach_the_rerank_call_like_on_rerank() -> None:
    route = _rerank_route()
    logging_fields: Final = {"success_callback": ["langfuse"], "litellm_disabled_callbacks": ["generic_api"]}
    reranker: Final = router_reranker(
        route, _allow_every_model, "rerank-2.5", CALLER, _pass_through_key_limits(), {}, logging_fields
    )

    await rerank_order(QUERY, DOCUMENTS, reranker)

    sent: Final = route.await_args.args[0]
    assert {key: sent[key] for key in logging_fields} == logging_fields
    assert sent["model"] == "rerank-2.5"


@pytest.mark.parametrize(
    ("region", "forwarded"),
    (("eu", {"allowed_model_region": "eu"}), (None, {})),
    ids=("region-restricted-caller", "unrestricted-caller"),
)
@pytest.mark.asyncio
async def test_the_callers_model_region_reaches_the_router_like_on_rerank(
    region: Literal["eu"] | None, forwarded: Mapping[str, str]
) -> None:
    route = _rerank_route()
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", allowed_model_region=region)

    await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, caller, _pass_through_key_limits()))

    sent: Final = route.await_args.args[0]
    assert {key: sent[key] for key in sent if key == "allowed_model_region"} == forwarded


@pytest.mark.asyncio
async def test_the_rerank_model_sees_the_query_as_the_guardrails_rewrote_it() -> None:
    route = _rerank_route()
    key_limits = _key_limits(
        lambda user_api_key_dict, data, call_type: {
            **data,
            "query": "[MASKED]",
            "metadata": {**data["metadata"], "guardrail": "masked"},
        }
    )

    await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, CALLER, key_limits))

    sent: Final = route.await_args.args[0]
    assert sent["query"] == "[MASKED]"
    assert sent["metadata"]["guardrail"] == "masked"


def _pii_guardrail(
    user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, Mapping[str, object]], call_type: str
) -> Mapping[str, Mapping[str, object]]:
    assigned: Final = data["metadata"].get("guardrails")
    if isinstance(assigned, list) and "pii-mask" in assigned:
        raise HTTPException(status_code=400, detail="blocked by pii-mask")
    return data


@pytest.mark.asyncio
async def test_a_guardrail_assigned_to_the_calling_key_runs_on_the_rerank_call() -> None:
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", metadata={"guardrails": ["pii-mask"]})
    route = _rerank_route()
    key_limits = _key_limits(_pii_guardrail)

    with patch(  # test-quality-ok: key guardrails are gated on this proxy global, as on /rerank
        "litellm.proxy.proxy_server.premium_user", True
    ):
        outcome: Final = await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, caller, key_limits))

    assert outcome == RerankFailed(reason="rerank call failed: 400: blocked by pii-mask")
    route.assert_not_awaited()


RERANK_BUDGET: Final = {"rerank-2.5": {"budget_limit": 0.0001, "time_period": "1d"}}


async def _key_within_budget(limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, caller: UserAPIKeyAuth) -> bool:
    return await limiter.is_key_within_model_budget(user_api_key_dict=caller, model="rerank-2.5")


async def _user_within_budget(limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, caller: UserAPIKeyAuth) -> bool:
    return await limiter.is_user_within_model_budget(
        user_id="user-1", user_model_max_budget=RERANK_BUDGET, model="rerank-2.5", team_id="team-1"
    )


@pytest.mark.parametrize(
    ("budget", "within_budget"),
    (
        ({"model_max_budget": RERANK_BUDGET}, _key_within_budget),
        ({"user_model_max_budget": RERANK_BUDGET}, _user_within_budget),
    ),
    ids=("key-budget", "user-budget"),
)
@pytest.mark.asyncio
async def test_rerank_spend_counts_toward_the_callers_per_model_budget(
    budget: Mapping[str, object],
    within_budget: Callable[[PROXY_VirtualKeyModelMaxBudgetLimiter, UserAPIKeyAuth], Awaitable[bool]],
) -> None:
    caller: Final = UserAPIKeyAuth(
        api_key="hashed-caller-key", token="hashed-caller-key", team_id="team-1", user_id="user-1", **budget
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    route = _rerank_route()
    await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, caller, _pass_through_key_limits()))
    sent_metadata: Final = route.await_args.args[0]["metadata"]
    assert await within_budget(limiter, caller)

    await limiter.async_log_success_event(
        {
            "standard_logging_object": {
                "call_type": "arerank",
                "response_cost": 0.001,
                "model": "cohere/rerank-v3.5",
                "model_group": "rerank-2.5",
                "metadata": sent_metadata,
            },
            "litellm_params": {"metadata": sent_metadata},
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    with pytest.raises(BudgetExceededError):
        await within_budget(limiter, caller)


@pytest.mark.asyncio
async def test_a_key_over_its_limit_never_reaches_the_rerank_model() -> None:
    route = _rerank_route()
    over_limit: Final = ProxyRateLimitError(detail="rpm exceeded")
    key_limits = _key_limits(over_limit)

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, CALLER, key_limits))

    assert outcome == RerankFailed(reason=f"rerank call failed: {over_limit}")
    route.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_rerank_call_logs_with_the_callers_tags_and_redaction_opt_in() -> None:
    caller: Final = UserAPIKeyAuth(
        api_key="hashed-caller-key",
        metadata={"tags": ["key-tag", "shared"]},
        team_metadata={"tags": ["team-tag", "shared"]},
        project_metadata={"tags": ["project-tag"]},
    )
    route = _rerank_route()
    reranker: Final = router_reranker(
        route,
        _allow_every_model,
        "rerank-2.5",
        caller,
        _pass_through_key_limits(),
        {
            "Authorization": "Bearer sk-caller",
            "LiteLLM-Enable-Message-Redaction": "true",
            "litellm-disable-message-redaction": "true",
        },
        {},
    )

    await rerank_order(QUERY, DOCUMENTS, reranker)

    sent_metadata: Final = route.await_args.args[0]["metadata"]
    assert sent_metadata["tags"] == ["key-tag", "shared", "team-tag", "project-tag"]
    assert sent_metadata["inherited_tags"] == ["key-tag", "shared", "team-tag", "project-tag"]
    assert sent_metadata["headers"] == {"litellm-enable-message-redaction": "true"}


@pytest.mark.asyncio
async def test_a_caller_without_tags_or_redaction_headers_adds_neither() -> None:
    route = _rerank_route()

    await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, CALLER, _pass_through_key_limits()))

    sent_metadata: Final = route.await_args.args[0]["metadata"]
    assert "tags" not in sent_metadata
    assert sent_metadata["inherited_tags"] == []
    assert "headers" not in sent_metadata


@pytest.mark.asyncio
async def test_a_response_without_results_is_a_failure() -> None:
    route = AsyncMock(return_value=RerankResponse(id="rerank-1", results=None))

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, _allowed_reranker(route, CALLER, _pass_through_key_limits()))

    assert isinstance(outcome, RerankFailed)
    assert outcome.reason.startswith("rerank call failed: 1 validation error for _RerankData")


def _cohere_rerank_router(monkeypatch: pytest.MonkeyPatch) -> litellm.Router:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return litellm.Router(
        model_list=[
            {
                "model_name": "team-rerank",
                "litellm_params": {
                    "model": "cohere/rerank-v3.5",
                    "api_key": "test-key",
                    "api_base": "https://rerank.test",
                },
            }
        ]
    )


@pytest.mark.asyncio
async def test_the_proxy_route_sends_the_rerank_call_to_the_configured_deployment(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    provider: Final = respx_mock.post(host="rerank.test").respond(
        json={
            "id": "rerank-1",
            "results": [
                {"index": 0, "relevance_score": 0.2},
                {"index": 1, "relevance_score": 0.8},
                {"index": 2, "relevance_score": 0.5},
            ],
            "meta": {"billed_units": {"search_units": 1}},
        }
    )
    router: Final = _cohere_rerank_router(monkeypatch)
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", models=["team-rerank"])
    reranker: Final = router_reranker(
        proxy_rerank_route(router, caller),
        caller_model_gate(router, caller),
        "team-rerank",
        caller,
        _pass_through_key_limits(),
        {},
        {},
    )

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, reranker)

    assert outcome == (RerankScore(1, 0.8), RerankScore(2, 0.5), RerankScore(0, 0.2))
    sent: Final = json.loads(provider.calls.last.request.content)
    assert sent["query"] == QUERY
    assert sent["documents"] == list(DOCUMENTS)


@pytest.mark.asyncio
async def test_an_unprefixed_key_tag_routes_the_rerank_call_under_a_tag_routing_prefix(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    rerank_body: Final = {
        "id": "rerank-1",
        "results": [{"index": 0, "relevance_score": 0.9}],
        "meta": {"billed_units": {"search_units": 1}},
    }
    eu: Final = respx_mock.post(host="eu.rerank.test").respond(json=rerank_body)
    fallback: Final = respx_mock.post(host="default.rerank.test").respond(json=rerank_body)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "team-rerank",
                "litellm_params": {
                    "model": "cohere/rerank-v3.5",
                    "api_key": "test-key",
                    "api_base": f"https://{host}",
                    "tags": [tag],
                },
            }
            for host, tag in (("eu.rerank.test", "region-eu"), ("default.rerank.test", "default"))
        ],
        enable_tag_filtering=True,
        tag_routing_prefix="route:",
    )
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", metadata={"tags": ["region-eu"]})
    reranker: Final = router_reranker(
        proxy_rerank_route(router, caller),
        _allow_every_model,
        "team-rerank",
        caller,
        _pass_through_key_limits(),
        {},
        {},
    )

    await rerank_order(QUERY, DOCUMENTS, reranker)

    assert eu.call_count == 1
    assert fallback.call_count == 0


@pytest.mark.asyncio
async def test_a_rerank_model_missing_from_model_list_keeps_the_base_order(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    reranker: Final = router_reranker(
        proxy_rerank_route(_cohere_rerank_router(monkeypatch), CALLER),
        _allow_every_model,
        "not-in-model-list",
        CALLER,
        _pass_through_key_limits(),
        {},
        {},
    )

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, reranker)

    assert isinstance(outcome, RerankFailed)
    assert "Invalid model name" in outcome.reason
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_a_key_whose_model_allowlist_lacks_the_rerank_model_keeps_the_base_order(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    router: Final = _cohere_rerank_router(monkeypatch)
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", models=["text-embedding-3-small"])
    key_limits: Final = _pass_through_key_limits()
    reranker: Final = router_reranker(
        proxy_rerank_route(router, caller), caller_model_gate(router, caller), "team-rerank", caller, key_limits, {}, {}
    )

    outcome: Final = await rerank_order(QUERY, DOCUMENTS, reranker)

    assert outcome == RerankFailed(reason="the caller may not use team-rerank (denied)")
    key_limits.pre_call_hook.assert_not_awaited()
    assert not respx_mock.calls
