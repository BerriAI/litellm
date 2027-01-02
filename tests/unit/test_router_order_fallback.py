"""
Tests for order-based fallback routing.

When deployments have `order` set in litellm_params, lower order deployments
should be tried first, and higher order deployments should be used as fallbacks
when lower order deployments fail.
"""

import json
from typing import Callable, Final, Optional

import httpx2 as httpx
import pytest
import respx
import time_machine
from fastapi import HTTPException
from openai import AsyncOpenAI

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger, Span
from litellm.router_utils.prompt_caching_cache import PromptCachingCache
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import RouterRateLimitError
from litellm.utils import get_deployment_order, get_order_filtered_deployments

# ---------------------------------------------------------------------------
# Unit tests for get_order_filtered_deployments
# ---------------------------------------------------------------------------


class TestGetOrderFilteredDeployments:
    def _make_deployment(self, order: Optional[int], dep_id: str) -> dict:
        params: dict = {"model": "gpt-4o", "api_key": "key"}
        if order is not None:
            params["order"] = order
        return {
            "model_name": "test-model",
            "litellm_params": params,
            "model_info": {"id": dep_id},
        }

    def test_returns_min_order_group(self):
        deps = [
            self._make_deployment(1, "a"),
            self._make_deployment(2, "b"),
            self._make_deployment(1, "c"),
        ]
        result = get_order_filtered_deployments(deps)
        assert len(result) == 2
        assert all(d["model_info"]["id"] in ("a", "c") for d in result)

    def test_target_order_filters_to_exact_level(self):
        deps = [
            self._make_deployment(1, "a"),
            self._make_deployment(2, "b"),
            self._make_deployment(3, "c"),
        ]
        result = get_order_filtered_deployments(deps, target_order=2)
        assert len(result) == 1
        assert result[0]["model_info"]["id"] == "b"

    def test_target_order_no_match_returns_empty(self):
        deps = [
            self._make_deployment(1, "a"),
            self._make_deployment(2, "b"),
        ]
        result = get_order_filtered_deployments(deps, target_order=99)
        assert result == []

    def test_target_order_no_match_does_not_reselect_lower_order(self):
        deps = [
            self._make_deployment(1, "a"),
            self._make_deployment(2, "b"),
        ]
        remaining_after_pre_call = [deps[0]]
        result = get_order_filtered_deployments(remaining_after_pre_call, target_order=2)
        assert result == []

    def test_no_order_set_returns_all(self):
        deps = [
            self._make_deployment(None, "a"),
            self._make_deployment(None, "b"),
        ]
        result = get_order_filtered_deployments(deps)
        assert len(result) == 2

    def test_empty_list(self):
        result = get_order_filtered_deployments([])
        assert result == []

    def test_single_order_returns_all_with_that_order(self):
        deps = [
            self._make_deployment(1, "a"),
            self._make_deployment(1, "b"),
        ]
        result = get_order_filtered_deployments(deps)
        assert len(result) == 2


def test_get_deployment_order_reads_a_non_number_as_unordered():
    assert get_deployment_order({"litellm_params": {"order": "first"}}) is None
    assert get_deployment_order({"litellm_params": {"order": "2"}}) == 2


# ---------------------------------------------------------------------------
# Integration tests for order-based fallback in Router
# ---------------------------------------------------------------------------


def test_router_order_without_pre_call_checks():
    """Order filtering should work even when enable_pre_call_checks=False (default)."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "from order 1",
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "from order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
        enable_pre_call_checks=False,
    )

    for _ in range(20):
        response = router.completion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response._hidden_params["model_id"] == "1"


def test_router_order_no_fallback_when_healthy():
    """When order=1 is healthy, order=2 should never be used."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "from order 1",
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "from order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
    )

    for _ in range(50):
        response = router.completion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response._hidden_params["model_id"] == "1"


@pytest.mark.asyncio
async def test_router_order_fallback_on_failure():
    """When order=1 fails, order=2 should be tried as fallback."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad-key",
                    "mock_response": Exception("connection error"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good-key",
                    "mock_response": "success from order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "2"


@pytest.mark.asyncio
async def test_router_order_fallback_three_levels():
    """When order=1 and order=2 both fail, order=3 should be tried."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail 2"),
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "success from order 3",
                    "order": 3,
                },
                "model_info": {"id": "3"},
            },
        ],
        num_retries=0,
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "3"


@pytest.mark.asyncio
async def test_router_order_fallback_then_external_fallback():
    """When all order levels fail, external fallbacks should be tried."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 2"),
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
            {
                "model_name": "fallback-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "success from external fallback",
                },
                "model_info": {"id": "fallback"},
            },
        ],
        fallbacks=[{"test-model": ["fallback-model"]}],
        num_retries=0,
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "fallback"


@pytest.mark.asyncio
async def test_router_order_fallback_with_non_standard_fallbacks():
    """Non-standard fallback formats (e.g. fallbacks=["model-name"]) passed
    per-request should still be tried after all order levels are exhausted."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 2"),
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
            {
                "model_name": "fallback-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "success from non-standard fallback",
                },
                "model_info": {"id": "fallback"},
            },
        ],
        num_retries=0,
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        fallbacks=["fallback-model"],  # non-standard format, passed per-request
    )
    assert response._hidden_params["model_id"] == "fallback"


@pytest.mark.asyncio
async def test_router_order_fallback_with_wildcard_model_group():
    """Wildcard model groups should also advance across order levels."""
    router = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "good",
                    "mock_response": "success from wildcard order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
    )

    response = await router.acompletion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "2"


@pytest.mark.asyncio
async def test_router_order_fallback_with_hidden_model_group_alias():
    router = Router(
        model_list=[
            {
                "model_name": "canonical-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "canonical-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "success from order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        model_group_alias={"hidden-alias": {"model": "canonical-model", "hidden": True}},
        num_retries=0,
    )

    assert "hidden-alias" not in {deployment["model_name"] for deployment in router.get_model_list() or []}

    response = await router.acompletion(
        model="hidden-alias",
        messages=[{"role": "user", "content": "hi"}],
    )

    assert response._hidden_params["model_id"] == "2"


@pytest.mark.asyncio
async def test_router_order_fallback_does_not_reselect_order_1_when_order_2_is_filtered_out():
    class _DropOrder2(CustomLogger):
        async def async_filter_deployments(
            self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
        ):
            return [d for d in healthy_deployments if get_deployment_order(d) != 2]

    drop_order_2: Final = _DropOrder2()
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "litellm.RateLimitError",
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "success from order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
    )
    litellm.callbacks.append(drop_order_2)
    try:
        with pytest.raises(RouterRateLimitError, match="No deployments available") as exc_info:
            await router.acompletion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert "success from order 2" not in str(exc_info.value)
    finally:
        litellm.callbacks.remove(drop_order_2)


@pytest.mark.asyncio
async def test_router_order_fallback_keeps_the_provider_error_when_the_next_order_has_no_matching_deployment(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad credential", "type": "invalid_request_error"}})
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "key", "order": 1, "tags": ["provider:first"]},
                "model_info": {"id": "first"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": "never reached",
                    "order": 2,
                    "tags": ["provider:second"],
                },
                "model_info": {"id": "second"},
            },
        ],
        enable_tag_filtering=True,
        num_retries=0,
        disable_cooldowns=True,
    )

    with pytest.raises(litellm.AuthenticationError) as exc_info:
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&provider:first"]},
        )

    assert exc_info.value.status_code == 401
    assert provider_route.call_count == 1


def _tier(order: int, deployment_id: str, **params: object) -> dict[str, object]:
    return {
        "model_name": "test-model",
        "litellm_params": {"model": "gpt-4o", "api_key": "key", "order": order, **params},
        "model_info": {"id": deployment_id},
    }


@pytest.mark.parametrize("routing_strategy", ["usage-based-routing", "latency-based-routing"])
@pytest.mark.parametrize(
    "later_tiers",
    [
        pytest.param([], id="rate_limited_tier_is_last"),
        pytest.param(
            [_tier(3, "third", mock_response="never reached", tags=["provider:third"])],
            id="a_tier_the_request_cannot_use_follows_it",
        ),
    ],
)
@pytest.mark.asyncio
async def test_router_order_fallback_stays_retryable_when_a_later_order_is_at_its_rpm_limit(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    routing_strategy: str,
    later_tiers: list[dict[str, object]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
    )
    router: Final = Router(
        model_list=[
            _tier(1, "first", tags=["provider:main"]),
            _tier(2, "second", mock_response="served by order 2", rpm=1, tags=["provider:main"]),
            *later_tiers,
        ],
        routing_strategy=routing_strategy,
        enable_tag_filtering=True,
        num_retries=0,
        disable_cooldowns=True,
    )
    request: Final = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"tags": ["&provider:main"]},
    }

    # One fixed minute, so both calls count against the same rpm window. It is in the future because
    # the usage counters expire on the real clock
    with time_machine.travel("2099-07-15T10:17:05Z", tick=False):
        served: Final = await router.acompletion(**request)
        assert served.choices[0].message.content == "served by order 2"

        with pytest.raises(RouterRateLimitError, match="No deployments available"):
            await router.acompletion(**request)


def _capacity_refusal() -> Exception:
    return HTTPException(429, "capacity_limit", headers={"Retry-After": "7"})


@pytest.mark.parametrize(
    ("refusal", "tries_let_through", "num_retries", "first_response", "later_tiers", "raised"),
    [
        pytest.param(
            _capacity_refusal,
            (),
            0,
            "never reached",
            [("second", "provider:second", "never reached")],
            (HTTPException, 429, "capacity_limit", {"Retry-After": "7"}),
            id="a refusal with a status stays when the next order has no matching deployment",
        ),
        pytest.param(
            lambda: ValueError("filter bug"),
            (),
            0,
            "never reached",
            [("second", "provider:second", "never reached")],
            (RouterRateLimitError, 429, None, None),
            id="a plain error from the filter gives way to the empty order",
        ),
        pytest.param(
            _capacity_refusal,
            (),
            0,
            "never reached",
            [
                ("second", "provider:first", "litellm.InternalServerError"),
                ("third", "provider:third", "never reached"),
            ],
            (RouterRateLimitError, 429, None, None),
            id="a refusal gives way once a later order called a deployment that failed",
        ),
        pytest.param(
            _capacity_refusal,
            (1,),
            1,
            "litellm.InternalServerError",
            [("second", "provider:second", "never reached")],
            (RouterRateLimitError, 429, None, None),
            id="a refusal of the retry gives way once the first try called a deployment that failed",
        ),
        pytest.param(
            _capacity_refusal,
            (2,),
            2,
            "litellm.InternalServerError",
            [("second", "provider:second", "never reached")],
            (RouterRateLimitError, 429, None, None),
            id="a refusal of the last retry gives way once an earlier retry called a deployment that failed",
        ),
    ],
)
@pytest.mark.asyncio
async def test_router_order_fallback_ending_on_an_order_with_no_matching_deployment_after_a_filter_refusal(
    refusal: Callable[[], Exception],
    tries_let_through: tuple[int, ...],
    num_retries: int,
    first_response: str,
    later_tiers: list[tuple[str, str, str]],
    raised: tuple[type[Exception], int, Optional[str], Optional[dict[str, str]]],
):
    class _RefuseOrder1(CustomLogger):
        calls: int = 0

        async def async_filter_deployments(
            self,
            model: str,
            healthy_deployments: list[dict[str, object]],
            messages: Optional[list[AllMessageValues]],
            request_kwargs: Optional[dict[str, object]] = None,
            parent_otel_span: Optional[Span] = None,
        ) -> list[dict[str, object]]:
            self.calls += 1
            if (request_kwargs or {}).get("_target_order") in (None, 1) and self.calls not in tries_let_through:
                raise refusal()
            return healthy_deployments

    refuse_order_1: Final = _RefuseOrder1()
    router: Final = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "key",
                    "mock_response": mock_response,
                    "order": order,
                    "tags": [tag],
                },
                "model_info": {"id": name},
            }
            for order, (name, tag, mock_response) in enumerate(
                [("first", "provider:first", first_response), *later_tiers], 1
            )
        ],
        enable_tag_filtering=True,
        num_retries=num_retries,
        disable_cooldowns=True,
    )
    litellm.callbacks.append(refuse_order_1)
    try:
        with pytest.raises(raised[0]) as exc_info:
            await router.acompletion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                metadata={"tags": ["&provider:first"]},
            )
    finally:
        litellm.callbacks.remove(refuse_order_1)
    error: Final = exc_info.value
    assert (
        type(error),
        getattr(error, "status_code", None),
        getattr(error, "detail", None),
        getattr(error, "headers", None),
    ) == raised


@pytest.mark.asyncio
async def test_router_order_fallback_ignores_prompt_cache_pin_on_target_order():
    messages = [{"role": "user", "content": "word " * 5000}]
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("azure peak load"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "success from order 2",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
        optional_pre_call_checks=["prompt_caching"],
    )
    await PromptCachingCache(cache=router.prompt_caching_pin_cache).async_add_model_id(
        model_id="1",
        messages=messages,
        tools=None,
    )
    response = await router.acompletion(model="test-model", messages=messages)
    assert response._hidden_params["model_id"] == "2"


@pytest.mark.asyncio
async def test_router_order_fallback_retries_keep_target_order():
    seen_target_orders: Final = []

    class _RecordTargetOrder(CustomLogger):
        async def async_filter_deployments(
            self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
        ):
            seen_target_orders.append((request_kwargs or {}).get("_target_order"))
            return healthy_deployments

    recorder: Final = _RecordTargetOrder()
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("fail order 2"),
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=1,
    )
    litellm.callbacks.append(recorder)
    try:
        with pytest.raises(Exception, match="fail order 2"):
            await router.acompletion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
    finally:
        litellm.callbacks.remove(recorder)
    assert seen_target_orders.count(2) >= 2


@pytest.mark.asyncio
async def test_text_completion_order_fallback_hop_does_not_send_target_order_upstream():
    upstream_bodies: Final[list[dict]] = []

    def _upstream(request: httpx.Request) -> httpx.Response:
        upstream_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 0,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"text": "ok from order 2", "index": 0, "logprobs": None, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    upstream_client: Final = AsyncOpenAI(
        api_key="key",
        base_url="http://upstream.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_upstream)),
    )
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "text-completion-openai/gpt-3.5-turbo-instruct",
                    "api_key": "key",
                    "mock_response": Exception("fail order 1"),
                    "order": 1,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "text-completion-openai/gpt-3.5-turbo-instruct",
                    "api_key": "key",
                    "api_base": "http://upstream.test",
                    "order": 2,
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
    )
    try:
        response = await router.atext_completion(model="test-model", prompt="hi", client=upstream_client)
    finally:
        await upstream_client.close()

    assert response._hidden_params["model_id"] == "2"
    assert upstream_bodies
    assert all("_target_order" not in body for body in upstream_bodies)


_OPENAI_RESPONSES_URL: Final = "https://api.openai.com/v1/responses"
_MANTLE_RESPONSES_URL: Final = "https://bedrock-mantle.us-east-1.api.aws/openai/v1/responses"
_OVERLOADED_UPSTREAM: Final = {"error": {"message": "overloaded", "type": "server_error", "code": "server_error"}}


def _completed_response_body(response_id: str, model: str, text: str) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": model,
        "output": [
            {
                "id": f"msg_{response_id}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def _responses_history_with_order_1_reasoning() -> list[dict]:
    return [
        {"type": "message", "role": "user", "content": "What is 17*23?"},
        {
            "type": "reasoning",
            "id": "rs_order1",
            "encrypted_content": "gAAAAA-minted-by-order-1",
            "summary": [{"type": "summary_text", "text": "multiply 17 by 23"}],
        },
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "391"}]},
        {"type": "message", "role": "user", "content": "And 19*21?"},
    ]


def _responses_history_without_order_1_encrypted_reasoning() -> list[dict]:
    return [
        {"type": "message", "role": "user", "content": "What is 17*23?"},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "multiply 17 by 23"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "391"}]},
        {"type": "message", "role": "user", "content": "And 19*21?"},
    ]


def _openai_then_mantle_order_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {"model": "openai/gpt-6-astra", "api_key": "openai-key", "order": 1},
                "model_info": {"id": "openai-order-1"},
            },
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "bedrock_mantle/openai.gpt-6-astra",
                    "api_key": "mantle-bearer-token",
                    "aws_region_name": "us-east-1",
                    "order": 2,
                },
                "model_info": {"id": "mantle-order-2"},
            },
        ],
        num_retries=0,
    )


def _two_openai_orders_on_one_encryption_boundary_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "openai/gpt-6-astra",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "openai-key",
                    "order": 1,
                },
                "model_info": {"id": "openai-order-1"},
            },
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "openai/gpt-6-astra-mini",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "openai-key",
                    "order": 2,
                },
                "model_info": {"id": "openai-order-2"},
            },
        ],
        num_retries=0,
    )


@pytest.mark.asyncio
async def test_responses_order_fallback_hop_drops_the_encrypted_reasoning_the_next_provider_cannot_decrypt(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post(_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(500, json=_OVERLOADED_UPSTREAM)
    )
    mantle_route: Final = respx_mock.post(_MANTLE_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_completed_response_body("resp_mantle", "openai.gpt-6-astra", "399"))
    )

    response = await _openai_then_mantle_order_router().aresponses(
        model="gpt-6-astra", input=_responses_history_with_order_1_reasoning(), store=False
    )

    assert response._hidden_params["model_id"] == "mantle-order-2"
    assert json.loads(openai_route.calls.last.request.read())["input"] == _responses_history_with_order_1_reasoning()
    assert (
        json.loads(mantle_route.calls.last.request.read())["input"]
        == _responses_history_without_order_1_encrypted_reasoning()
    )


@pytest.mark.asyncio
async def test_responses_order_fallback_hop_keeps_the_encrypted_reasoning_the_same_boundary_can_decrypt(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post(_OPENAI_RESPONSES_URL).mock(
        side_effect=[
            httpx.Response(500, json=_OVERLOADED_UPSTREAM),
            httpx.Response(200, json=_completed_response_body("resp_order2", "gpt-6-astra-mini", "399")),
        ]
    )

    response = await _two_openai_orders_on_one_encryption_boundary_router().aresponses(
        model="gpt-6-astra", input=_responses_history_with_order_1_reasoning(), store=False
    )

    assert response._hidden_params["model_id"] == "openai-order-2"
    assert [json.loads(call.request.read())["input"] for call in openai_route.calls] == [
        _responses_history_with_order_1_reasoning(),
        _responses_history_with_order_1_reasoning(),
    ]


def test_check_non_standard_fallback_format():
    from litellm.router_utils.fallback_event_handlers import (
        check_non_standard_fallback_format,
    )

    # Standard formats
    assert check_non_standard_fallback_format([{"gpt-3.5-turbo": ["claude-3-haiku"]}]) == False
    assert check_non_standard_fallback_format([{"model": ["qwen-backup"]}]) == False
    assert check_non_standard_fallback_format([{"model": ["qwen-backup"], "region": ["us-east-1"]}]) == False

    # Non-standard formats
    assert check_non_standard_fallback_format([{"model": "qwen-backup"}]) == True
    assert (
        check_non_standard_fallback_format([{"model": "qwen-backup", "messages": [{"role": "user", "content": "hi"}]}])
        == True
    )
    assert check_non_standard_fallback_format([{"model": ["qwen-backup"], "api_key": "some-key"}]) == True
