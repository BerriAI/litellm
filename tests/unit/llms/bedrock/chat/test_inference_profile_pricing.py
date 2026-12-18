import asyncio
import time
from collections.abc import Iterator
from typing import Final

import pytest

from litellm.llms.bedrock.chat.inference_profile_pricing import (
    InferenceProfileModels,
    PricedModel,
    ProfileLookup,
    ProfileLookupFailure,
)

_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6"
_MODEL: Final = "anthropic.claude-sonnet-5-5"
_RETRY_SECONDS: Final = 600.0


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
    models: Final = InferenceProfileModels(8, _RETRY_SECONDS, 1.0, clock)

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
    answer: Final = asyncio.Event()
    calls: Final[list[str]] = []  # mutable-ok: the lookup records each time it runs

    async def lookup() -> ProfileLookup:
        calls.append(_ARN)
        await answer.wait()
        return PricedModel(_MODEL)

    models: Final = InferenceProfileModels(8, _RETRY_SECONDS, 10.0, time.monotonic)
    waiting: Final = asyncio.gather(*(models.amodel_id(_ARN, lookup) for _ in range(3)))
    await asyncio.sleep(0)
    answer.set()

    assert await waiting == [_MODEL, _MODEL, _MODEL]
    assert calls == [_ARN]
