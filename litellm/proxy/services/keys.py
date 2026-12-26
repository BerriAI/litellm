"""Reads the shared keys services use, and rides out a short secret manager outage on the last good one."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from cachetools import TTLCache

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.catalog import Service
from litellm.proxy.services.placement import PlacedKeys, place_keys
from litellm.types.proxy.services import Placement, ServiceDefinition

FRESH_SECONDS: Final = 60
KEPT_SECONDS: Final = 300
READ_SECONDS: Final = 10.0

ReadSecret: TypeAlias = Callable[[str], Awaitable[str | None]]


@dataclass(frozen=True, slots=True)
class _Kept:
    secret: str
    read_at: float

    def __repr__(self) -> str:
        return "_Kept(secret=***)"


def ref_allowed(ref: str, prefixes: Sequence[str]) -> bool:
    return any(prefix and ref.startswith(prefix) for prefix in prefixes)


class SharedKeys:
    __slots__ = ("_clock", "_kept", "_prefixes", "_read")

    def __init__(
        self, read: ReadSecret, prefixes: Callable[[], Sequence[str]], clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._read: Final = read
        self._prefixes: Final = prefixes
        self._clock: Final = clock
        self._kept: Final = TTLCache[str, _Kept](maxsize=1_000, ttl=KEPT_SECONDS, timer=clock)

    async def place(self, service: ServiceDefinition) -> PlacedKeys | SessionRefusal:
        secrets: Final = await asyncio.gather(*(self._secret(service, placement) for placement in service.auth))
        found: Final = tuple(
            (placement, secret) for placement, secret in zip(service.auth, secrets, strict=True) if secret is not None
        )
        if len(found) != len(service.auth):
            return _unreadable(service)
        return place_keys(found)

    async def _secret(self, service: ServiceDefinition, placement: Placement) -> str | None:
        ref: Final = placement.ref
        if ref is None or not ref_allowed(ref, self._prefixes()):
            verbose_proxy_logger.error(
                "Service %s names a secret outside general_settings.service_secret_prefixes, so it is not read",
                service.name,
            )
            return None
        kept: Final = self._kept.get(ref)
        if kept is not None and self._clock() - kept.read_at < FRESH_SECONDS:
            return kept.secret
        try:
            secret: Final = await asyncio.wait_for(self._read(ref), READ_SECONDS)
        except Exception as error:  # noqa: BLE001  # secret managers raise their own error types
            verbose_proxy_logger.error("Could not read the key for service %s: %s", service.name, type(error).__name__)
            still_kept: Final = self._kept.get(ref)
            return still_kept.secret if still_kept is not None else None
        if not secret or not sendable(secret):
            self._kept.pop(ref, None)
            verbose_proxy_logger.error("The key for service %s is missing or is not one line of text", service.name)
            return None
        self._kept[ref] = _Kept(secret, self._clock())
        return secret


FindPersonalKey: TypeAlias = Callable[[str, Service], Awaitable[str | None]]


@dataclass(frozen=True, slots=True)
class ServiceKeys:
    """The key for one call: the shared one, or the one the session's person connected, and never one for the other."""

    shared: SharedKeys
    find_personal: FindPersonalKey

    async def place(self, service: Service, user_id: str | None) -> PlacedKeys | SessionRefusal:
        definition: Final = service.definition
        if not service.personal:
            return await self.shared.place(definition)
        try:
            key: Final = await asyncio.wait_for(self.find_personal(user_id, service), READ_SECONDS) if user_id else None
        except Exception as error:  # noqa: BLE001  # the database layers raise their own error types
            verbose_proxy_logger.error("Could not read a key for service %s: %s", definition.name, type(error).__name__)
            return _unreadable(definition)
        if key is None:
            return SessionRefusal(
                "credential_not_connected", f"This person has not connected their own key for {definition.name}"
            )
        return place_keys(tuple((placement, key) for placement in definition.auth))


def _unreadable(service: ServiceDefinition) -> SessionRefusal:
    return SessionRefusal("credential_unavailable", f"LiteLLM can't read the key for {service.name} right now")


def sendable(secret: str) -> bool:
    return secret.isascii() and secret.isprintable() and secret == secret.strip()
