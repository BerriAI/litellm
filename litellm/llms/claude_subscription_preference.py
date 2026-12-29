"""
An Anthropic deployment that carries its own API key and names a Claude subscription credential
spends the subscription first, and the API key while the subscription is rate limited.
"""

import hashlib
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Final, TypeVar

import httpx

from litellm.exceptions import RateLimitError, RateLimitErrorCategory
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX

_DEFAULT_PAUSE_SECONDS: Final = 60.0

T = TypeVar("T")


def _seconds(headers: httpx.Headers, name: str, since: float = 0.0) -> float | None:
    try:
        return float(headers[name]) - since if name in headers else None
    except ValueError:
        return None


class SubscriptionPauses:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock: Final = clock
        self._until: Final[dict[str, float]] = {}  # mutable-ok: one resume time per saved subscription

    def is_paused(self, key: str) -> bool:
        return self._clock() < self._until.get(key, 0.0)

    def pause(self, key: str, limited: RateLimitError) -> None:
        now: Final = self._clock()
        headers: Final = limited.response.headers
        waits: Final = (
            _seconds(headers, "retry-after"),
            _seconds(headers, "anthropic-ratelimit-unified-reset", since=now),
        )
        self._until[key] = now + next((wait for wait in waits if wait is not None and wait > 0), _DEFAULT_PAUSE_SECONDS)


_PAUSES: Final = SubscriptionPauses()


@dataclass(frozen=True, slots=True)
class SubscriptionWithApiKey:
    pause_key: str
    subscription: Mapping[str, object]
    metered: Mapping[str, object]
    pauses: SubscriptionPauses

    def _pause(self, limited: RateLimitError) -> None:
        if limited.category != RateLimitErrorCategory.VENDOR_RATE_LIMIT.value:
            raise limited
        self.pauses.pause(self.pause_key, limited)

    def run(self, call: Callable[[Mapping[str, object]], T]) -> T:
        if self.pauses.is_paused(self.pause_key):
            return call(self.metered)
        try:
            return call(self.subscription)
        except RateLimitError as limited:
            self._pause(limited)
            return call(self.metered)

    async def arun(self, call: Callable[[Mapping[str, object]], Awaitable[T]]) -> T:
        if self.pauses.is_paused(self.pause_key):
            return await call(self.metered)
        try:
            return await call(self.subscription)
        except RateLimitError as limited:
            self._pause(limited)
            return await call(self.metered)


def subscription_with_api_key(
    request: Mapping[str, object], pauses: SubscriptionPauses = _PAUSES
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
    token: Final = str(credential.credential_values.get("api_key"))
    return SubscriptionWithApiKey(
        pause_key=f"{name}:{hashlib.sha256(token.encode()).hexdigest()}",
        subscription={**request, "api_key": None},
        metered={key: value for key, value in request.items() if key != "litellm_credential_name"},
        pauses=pauses,
    )
