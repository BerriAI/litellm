"""Regression tests for cancelling a ComplexityRouter semantic route-layer cold start."""

import asyncio

import pytest

from litellm.router_api import RoutingContext
from litellm.router_strategy.complexity_router.complexity_router import ComplexityRouter
from tests.unit.router_strategy.test_complexity_router import FakeEmbeddingRouter, requires_semantic_router


def _config() -> dict:
    return {
        "tiers": {
            "SIMPLE": "gpt-4o-mini",
            "MEDIUM": "gpt-4o",
            "COMPLEX": "claude-sonnet-4-20250514",
            "REASONING": "o1-preview",
        },
        "tier_boundaries": {
            "simple_medium": 0.25,
            "medium_complex": 0.50,
            "complex_reasoning": 0.75,
        },
        "keyword_tier_rules": [{"keywords": ["kubernetes deployment"], "tier": "REASONING"}],
        "semantic_keyword_matching": True,
        "embedding_model": "fake-embed",
        "match_threshold": 0.5,
    }


def _router(fake_router: FakeEmbeddingRouter) -> ComplexityRouter:
    return ComplexityRouter(
        model_name="test-router",
        ctx=RoutingContext(fake_router),
        complexity_router_config=_config(),
    )


@requires_semantic_router
@pytest.mark.asyncio
async def test_cancelled_cold_start_callers_do_not_duplicate_the_build():
    """Callers cancelled mid-build must not free the next caller into a duplicate build.

    A client disconnect during cold start cancels the awaiting coroutine while the worker
    thread keeps building the route index. With a bare `to_thread` awaited under the lock,
    the cancellation releases the lock and every later caller starts its own build and
    embedding calls. The shared build task must survive the cancellations and serve every
    caller.
    """
    import threading

    class BlockingEmbeddingRouter(FakeEmbeddingRouter):
        def __init__(self):
            super().__init__()
            self.build_started = threading.Event()
            self.release_build = threading.Event()

        def embedding(self, input, model, **kwargs):
            self.build_started.set()
            self.release_build.wait(timeout=5)
            return super().embedding(input, model, **kwargs)

    fake_router = BlockingEmbeddingRouter()
    router = _router(fake_router)
    messages = [{"role": "user", "content": "roll out my k8s cluster"}]

    def _request():
        return router.async_pre_routing_hook(model="test-model", request_kwargs={}, messages=messages)

    first_call = asyncio.ensure_future(_request())
    while not fake_router.build_started.is_set():
        await asyncio.sleep(0.01)

    queued_calls = [asyncio.ensure_future(_request()) for _ in range(4)]
    await asyncio.sleep(0.01)  # let the later callers reach the in-flight build
    calls = [first_call, *queued_calls]
    for call in calls:
        call.cancel()
    for call in calls:
        with pytest.raises(asyncio.CancelledError):
            await call

    healthy_call = asyncio.ensure_future(_request())
    await asyncio.sleep(0.05)  # a duplicate build would start here
    fake_router.release_build.set()
    result = await healthy_call

    assert result is not None
    assert result.model == "o1-preview"
    assert fake_router.utterance_embedding_count("kubernetes deployment") == 1
    assert router._semantic_routelayer is not None


@requires_semantic_router
@pytest.mark.asyncio
async def test_failed_cold_start_build_is_retried_by_the_next_request():
    """A build failing after its only caller was cancelled must still clear, not stay cached."""
    import threading

    class FailsOnceEmbeddingRouter(FakeEmbeddingRouter):
        def __init__(self):
            super().__init__()
            self.build_started = threading.Event()
            self.release_build = threading.Event()
            self.attempts = 0

        def embedding(self, input, model, **kwargs):
            self.attempts += 1
            attempt = self.attempts
            self.build_started.set()
            self.release_build.wait(timeout=5)
            if attempt == 1:
                raise ValueError("boom")
            return super().embedding(input, model, **kwargs)

    fake_router = FailsOnceEmbeddingRouter()
    router = _router(fake_router)
    messages = [{"role": "user", "content": "roll out my k8s cluster"}]

    def _request():
        return router.async_pre_routing_hook(model="test-model", request_kwargs={}, messages=messages)

    first_call = asyncio.ensure_future(_request())
    while not fake_router.build_started.is_set():
        await asyncio.sleep(0.01)
    first_call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_call

    # Nobody awaits the build now. Let the first attempt fail on its own.
    fake_router.release_build.set()
    build_task = router._semantic_routelayer_build_task
    assert build_task is not None
    while not build_task.done():
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)  # let the done callback clear the cached task

    assert router._semantic_routelayer_build_task is None

    result = await _request()

    assert result is not None
    assert result.model == "o1-preview"
    assert fake_router.utterance_embedding_count("kubernetes deployment") == 1
