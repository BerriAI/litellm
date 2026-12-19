import asyncio
import contextvars
import threading
import time
from collections.abc import Callable, Iterator
from typing import Final

import pytest

from litellm.llms.bedrock.chat.inference_profile_pricing import (
    InferenceProfileModels,
    PricedModel,
    ProfileLookup,
    ProfileLookupFailure,
    request_profile_pricing,
)

_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6"
_MODEL: Final = "anthropic.claude-sonnet-5-5"
_RETRY_SECONDS: Final = 600.0
_TRACE: Final = contextvars.ContextVar[str]("trace")


class _Clock:
    def __init__(self) -> None:
        self.now: float = 0.0

    def __call__(self) -> float:
        return self.now


class _ScriptedLookup:
    def __init__(self, outcomes: Iterator[ProfileLookup]) -> None:
        self._outcomes: Final = outcomes
        self.calls: int = 0

    def __call__(self) -> ProfileLookup:
        self.calls += 1
        return next(self._outcomes)


def test_a_failed_lookup_is_retried_after_the_retry_window_and_a_found_model_is_kept() -> None:
    clock: Final = _Clock()
    lookup: Final = _ScriptedLookup(iter((ProfileLookupFailure("AccessDeniedException"), PricedModel(_MODEL))))
    models: Final = InferenceProfileModels(8, _RETRY_SECONDS, 10.0, 1.0, clock)

    failed: Final = models.model_id(_ARN, lookup)
    clock.now = _RETRY_SECONDS - 1
    within_the_window: Final = models.model_id(_ARN, lookup)
    clock.now = _RETRY_SECONDS + 1
    after_the_window: Final = models.model_id(_ARN, lookup)
    clock.now = _RETRY_SECONDS * 1000
    much_later: Final = models.model_id(_ARN, lookup)

    assert (failed, within_the_window, after_the_window, much_later) == (None, None, _MODEL, _MODEL)
    assert lookup.calls == 2


@pytest.mark.asyncio
async def test_concurrent_calls_for_one_profile_share_one_lookup() -> None:
    answer: Final = threading.Event()
    calls: Final[list[str]] = []  # mutable-ok: the lookup records each time it runs

    def lookup() -> ProfileLookup:
        calls.append(_ARN)
        answer.wait(10.0)
        return PricedModel(_MODEL)

    models: Final = InferenceProfileModels(8, _RETRY_SECONDS, 10.0, 10.0, time.monotonic)
    waiting: Final = asyncio.gather(*(models.amodel_id(_ARN, lookup) for _ in range(3)))
    await asyncio.sleep(0)
    answer.set()

    assert await waiting == [_MODEL, _MODEL, _MODEL]
    assert calls == [_ARN]


class _ThreadLimit:
    def __init__(self, refusals: int) -> None:
        self.refusals: int = refusals

    def __call__(self, run: Callable[[], None]) -> None:
        if self.refusals > 0:
            self.refusals -= 1
            raise RuntimeError("can't start new thread")
        run()


def test_a_lookup_that_cannot_start_its_thread_leaves_the_call_unpriced_and_runs_on_the_next_call() -> None:
    lookup: Final = _ScriptedLookup(iter((PricedModel(_MODEL),)))
    models: Final = InferenceProfileModels(8, _RETRY_SECONDS, 10.0, 1.0, time.monotonic, _ThreadLimit(2))

    assert models.model_id(_ARN, lookup) is None
    assert asyncio.run(models.amodel_id(_ARN, lookup)) is None
    assert models.model_id(_ARN, lookup) == _MODEL
    assert lookup.calls == 1


def test_the_lookup_runs_in_the_context_of_the_call_that_started_it() -> None:
    models: Final = InferenceProfileModels(8, _RETRY_SECONDS, 10.0, 10.0, time.monotonic)

    def priced_by_trace() -> ProfileLookup:
        return PricedModel(_TRACE.get("no trace"))

    def call() -> str | None:
        _TRACE.set("trace of the call")
        return models.model_id(_ARN, priced_by_trace)

    assert contextvars.copy_context().run(call) == "trace of the call"


@pytest.mark.parametrize(
    ("model", "provider", "priced"),
    (
        pytest.param(f"bedrock/invoke/anthropic/{_ARN}", "bedrock", True, id="invoke"),
        pytest.param(f"bedrock/converse/{_ARN}", "bedrock", True, id="converse"),
        pytest.param(f"bedrock/{_ARN}", "bedrock", True, id="default-route"),
        pytest.param(f"bedrock/mantle/{_ARN}", "bedrock", False, id="mantle"),
        pytest.param(f"bedrock/invoke/{_ARN}", "sagemaker", False, id="another-provider"),
        pytest.param(f"bedrock/invoke/{_MODEL}", "bedrock", False, id="a-model-id"),
    ),
)
def test_a_request_is_priced_by_its_profile_only_on_a_bedrock_invoke_or_converse_profile_arn(
    model: str, provider: str, priced: bool
) -> None:
    pricing: Final = request_profile_pricing(model, provider, {})

    assert (pricing.arn if pricing is not None else None) == (_ARN if priced else None)
