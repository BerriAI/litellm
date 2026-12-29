"""
An Anthropic deployment that carries its own API key and names a Claude subscription credential
spends the subscription first, and the API key while the subscription is rate limited.
"""

import hashlib
import math
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from email.utils import mktime_tz, parsedate_tz
from typing import Final, TypeVar

import httpx2 as httpx

import litellm
from litellm._internal_context import resent_on
from litellm.exceptions import RateLimitError, RateLimitErrorCategory
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.exception_mapping_utils import (
    _get_response_headers,  # pyright: ignore[reportPrivateUsage]  # the shared read of a mapped error's vendor headers
)
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX

_DEFAULT_PAUSE_SECONDS: Final = 60.0

T = TypeVar("T")


def _number(value: str) -> float | None:
    try:
        number: Final = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _http_date(value: str) -> float | None:
    try:
        date: Final = parsedate_tz(value)
        return None if date is None else float(mktime_tz(date))
    except (ValueError, OverflowError):
        return None


def _resume_times(headers: httpx.Headers, now: float) -> Iterator[float]:
    retry_after: Final[str] = headers.get("retry-after", "")
    seconds: Final = _number(retry_after)
    resumes: Final = _http_date(retry_after) if seconds is None else now + seconds
    if resumes is not None:
        yield resumes
    unified_reset: Final[str] = headers.get("anthropic-ratelimit-unified-reset", "")
    reset: Final = _number(unified_reset)
    if reset is not None:
        yield reset


def _is_vendor_limit(error: Exception) -> bool:
    return isinstance(error, RateLimitError) and error.category == RateLimitErrorCategory.VENDOR_RATE_LIMIT.value


class SubscriptionPauses:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock: Final = clock
        self._until: Final[dict[str, float]] = {}  # mutable-ok: one resume time per saved subscription

    def is_paused(self, key: str) -> bool:
        return self._clock() < self._until.get(key, 0.0)

    def pause(self, key: str, limited: RateLimitError) -> None:
        now: Final = self._clock()
        headers: Final = _get_response_headers(limited) or httpx.Headers()
        resumes: Final = next(
            (moment for moment in _resume_times(headers, now) if moment > now),
            now + _DEFAULT_PAUSE_SECONDS,
        )
        self._until[key] = max(resumes, self._until.get(key, 0.0))


_PAUSES: Final = SubscriptionPauses()


@dataclass(frozen=True, slots=True)
class SubscriptionWithApiKey:
    pause_key: str
    subscription: Mapping[str, object]
    metered: Mapping[str, object]
    pauses: SubscriptionPauses

    def _pause(self, limited: RateLimitError) -> None:
        if not _is_vendor_limit(limited):
            raise limited
        self.pauses.pause(self.pause_key, limited)

    def run(self, call: Callable[[Mapping[str, object]], T]) -> T:
        if self.pauses.is_paused(self.pause_key):
            return call(self.metered)
        try:
            with resent_on(_is_vendor_limit):
                return call(self.subscription)
        except RateLimitError as limited:
            self._pause(limited)
            return call(self.metered)

    async def arun(self, call: Callable[[Mapping[str, object]], Awaitable[T]]) -> T:
        if self.pauses.is_paused(self.pause_key):
            return await call(self.metered)
        try:
            with resent_on(_is_vendor_limit):
                return await call(self.subscription)
        except RateLimitError as limited:
            self._pause(limited)
            return await call(self.metered)


def subscription_with_api_key(
    request: Mapping[str, object], model: object, pauses: SubscriptionPauses = _PAUSES
) -> SubscriptionWithApiKey | None:
    name: Final = request.get("litellm_credential_name")
    api_key: Final = request.get("api_key")
    if not isinstance(name, str) or not isinstance(api_key, str) or request.get("anthropic_auth_type") is not None:
        return None
    if not name or not api_key or api_key.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX):
        return None
    credential: Final = CredentialAccessor.find_credential(name)
    if credential is None or credential.credential_values.get("anthropic_auth_type") != "claude_subscription":
        return None
    called_model: Final = litellm.model_alias_map.get(model, model) if isinstance(model, str) else None
    provider: Final = request.get("custom_llm_provider") or inferred_provider(called_model)
    if provider != "anthropic":
        return None
    token: Final = str(credential.credential_values.get("api_key"))
    return SubscriptionWithApiKey(
        pause_key=f"{name}:{hashlib.sha256(token.encode()).hexdigest()}",
        subscription={**request, "api_key": None},
        metered={**request, "litellm_credential_name": None, "anthropic_auth_type": "api_key"},
        pauses=pauses,
    )
