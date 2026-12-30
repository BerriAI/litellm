import asyncio
import collections
import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from itertools import chain, count, repeat
from typing import Final, TypeAlias, cast
from unittest.mock import Mock

import httpx2 as httpx
import openai
import pytest
import respx
from openai import AsyncOpenAI, OpenAI
from prometheus_client import REGISTRY
from prometheus_client.samples import Sample
from redis.exceptions import ConnectionError as RedisConnectionError

import litellm
from litellm import _redis
from litellm.caching import redis_cache
from litellm.caching.caching import Cache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS,
    KUBERNETES_POD_ROUTING_KEY,
    REALTIME_SESSION_FAILURE_LOGGED_KEY,
    REALTIME_SESSION_REFUSAL_KEY,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.exceptions import MidStreamFallbackError
from litellm.google_genai.streaming_iterator import AsyncGoogleGenAIGenerateContentStreamingIterator
from litellm.images.streaming import AsyncImageStream, ImageStream
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.hidden_params import served_from_cache
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.custom_httpx.stream_close import aclose_if_supported
from litellm.redis.store_settings import RedisBreakerSettings
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_cooldowns import RouterCooldownStore
from litellm.redis.stores.router_pod_sessions import PodReservation, PodReservationFailure, RouterPodSessionStore
from litellm.redis.stores.router_usage import UsageCounter
from litellm.responses.streaming_iterator import SyncResponsesAPIStreamingIterator
from litellm.router import CustomRoutingStrategyBase, Router, router_arguments
from litellm.router_api import RoutingContext
from litellm.router_config import build_router_config
from litellm.router_rust.invoke.streaming import FallbackResponsesStreamWrapper
from litellm.router_utils import cooldown_callbacks
from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments, get_cooldown_deployments
from litellm.router_utils.kubernetes_pod_discovery import (
    KubernetesPod,
    KubernetesPodDiscovery,
    async_resolve_pods_after_bound,
    resolve_pods_after_bound,
)
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, UsageHost

_SERVICE_URL: Final = "http://vllm-headless.ns.svc.cluster.local:8000/v1"
_THREE_POD_CHAT_PATTERN: Final = re.compile(r"http://(?:10\.0\.0\.1|10\.0\.0\.2|10\.0\.0\.3):8000/v1/chat/completions")
_THREE_POD_RESPONSES_PATTERN: Final = re.compile(r"http://10\.0\.0\.[123]:8000/v1/responses")
_SocketAddress: TypeAlias = tuple[str, int] | tuple[str, int, int, int]
_AddrInfo: TypeAlias = tuple[socket.AddressFamily, socket.SocketKind, int, str, _SocketAddress]
_NO_POD_ERRNOS: Final = tuple(sorted((socket.EAI_NONAME, socket.EAI_NODATA)))
_CHAT_RESPONSE: Final = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1,
    "model": "my-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _deployment(
    api_base: str = _SERVICE_URL,
    kubernetes_pod_discovery: bool | None = True,
    *,
    model: str = "openai/my-model",
    rpm: int | None = None,
) -> dict[str, object]:
    params: Final = {
        "model": model,
        "api_base": api_base,
        "api_key": "fake",
        **({"rpm": rpm} if rpm is not None else {}),
        **({"kubernetes_pod_discovery": kubernetes_pod_discovery} if kubernetes_pod_discovery is not None else {}),
    }
    return {
        "model_name": "gpu-model",
        "litellm_params": params,
        "model_info": {"id": "registered-id"},
    }


class _ModelListRoutingStrategy(CustomRoutingStrategyBase):
    def __init__(self, router: Router) -> None:
        self._router: Final = router

    def get_available_deployment(self, *args: object, **kwargs: object) -> Mapping[str, object]:
        return self._router.model_list[0]

    async def async_get_available_deployment(self, *args: object, **kwargs: object) -> Mapping[str, object]:
        return self._router.model_list[0]


def _record(ip: str, port: int) -> _AddrInfo:
    address: Final = (ip, port, 0, 0) if ":" in ip else (ip, port)
    family: Final = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address)


def _records(*ips: str, port: int = 8000) -> list[_AddrInfo]:
    return [_record(ip, port) for ip in ips]


@pytest.mark.asyncio
async def test_async_lookup_pods_returns_sorted_unique_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        assert host == "vllm-headless.ns.svc.cluster.local"
        assert port == 8000
        assert type == socket.SOCK_STREAM
        return _records("10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1")

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    lookup: Final = await discovery.async_lookup_pods(_deployment())

    assert lookup is not None
    assert lookup.service_host == "vllm-headless.ns.svc.cluster.local"
    assert lookup.port == 8000
    assert lookup.pod_ips == ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    assert lookup.error is None


@pytest.mark.asyncio
async def test_async_lookup_pods_treats_authoritative_no_pods_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        raise socket.gaierror(socket.EAI_NONAME, "no ready pods")

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    lookup: Final = await discovery.async_lookup_pods(_deployment())

    assert lookup is not None
    assert lookup.pod_ips == ()
    assert lookup.error is None


@pytest.mark.asyncio
async def test_async_resolve_uses_service_url_and_caches_authoritative_no_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        raise socket.gaierror(socket.EAI_NONAME, "no ready pods")

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(clock=lambda: 0.0, proxy_environment=_empty_proxy_environment)
    missing: Final = _deployment()

    assert await discovery.async_resolve_deployment(missing) is missing
    assert await discovery.async_resolve_deployment(missing) is missing
    assert _api_base(missing) == _SERVICE_URL
    assert next(lookups) == 1


@pytest.mark.asyncio
async def test_async_lookup_pods_returns_non_authoritative_dns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        raise OSError("temporary DNS failure")

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    lookup: Final = await discovery.async_lookup_pods(_deployment())

    assert lookup is not None
    assert lookup.pod_ips == ()
    assert lookup.error == "temporary DNS failure"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "discovery_enabled"),
    [
        (_SERVICE_URL, False),
        ("https://vllm-headless.ns.svc.cluster.local:8000/v1", True),
        ("http://10.0.0.4:8000/v1", True),
    ],
)
async def test_async_lookup_pods_skips_ineligible_deployments(
    monkeypatch: pytest.MonkeyPatch,
    api_base: str,
    discovery_enabled: bool,
) -> None:
    loop: Final = asyncio.get_running_loop()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return _records("10.0.0.1")

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    lookup: Final = await discovery.async_lookup_pods(
        _deployment(api_base=api_base, kubernetes_pod_discovery=discovery_enabled)
    )

    assert lookup is None
    assert next(lookups) == 0


@pytest.mark.asyncio
async def test_async_lookup_pods_does_not_cache_or_advance_round_robin_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    async_lookups: Final = count()
    sync_lookups: Final = count()

    async def async_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(async_lookups)
        return _records("10.0.0.9")

    def sync_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(sync_lookups)
        return _records("10.0.0.1", "10.0.0.2")

    monkeypatch.setattr(loop, "getaddrinfo", async_getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", sync_getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=30,
        proxy_environment=_empty_proxy_environment,
    )

    first_lookup: Final = await discovery.async_lookup_pods(_deployment())
    first_resolution: Final = discovery.resolve_deployment(_deployment())
    second_lookup: Final = await discovery.async_lookup_pods(_deployment())
    second_resolution: Final = discovery.resolve_deployment(_deployment())

    assert first_lookup is not None
    assert first_lookup.pod_ips == ("10.0.0.9",)
    assert second_lookup is not None
    assert second_lookup.pod_ips == ("10.0.0.9",)
    assert _api_base(first_resolution) == "http://10.0.0.1:8000/v1"
    assert _api_base(second_resolution) == "http://10.0.0.2:8000/v1"
    assert next(async_lookups) == 2
    assert next(sync_lookups) == 1


def _clock(ticks: tuple[float, ...]) -> Callable[[], float]:
    timestamps: Final = iter(ticks)

    def monotonic() -> float:
        return next(timestamps)

    return monotonic


def _proxy_environment(no_proxy: str) -> Callable[[], Mapping[str, str]]:
    return lambda: {"http": "http://proxy.example:8080", "no": no_proxy}


def _empty_proxy_environment() -> Mapping[str, str]:
    return {}


def _clear_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the proxy environment the router's own pod discovery reads, so it substitutes pod IPs."""
    for name in tuple(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


def _stub_sync_dns(monkeypatch: pytest.MonkeyPatch, *ips: str) -> None:
    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records(*ips, port=int(port or 8000))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _api_base(deployment: Mapping[str, object]) -> str:
    params: Final = deployment["litellm_params"]
    assert isinstance(params, Mapping)
    api_base: Final = params["api_base"]
    assert isinstance(api_base, str)
    return api_base


def _ranked_session_ips(session_id: str) -> tuple[str, ...]:
    ips: Final = ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    return tuple(
        sorted(
            ips,
            key=lambda ip: (
                -int.from_bytes(hashlib.blake2b(f"{session_id}\x00{ip}".encode(), digest_size=8).digest(), "big"),
                ip,
            ),
        )
    )


def test_session_hash_ranking_matches_full_hash_for_large_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ips: Final = ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    _stub_sync_dns(monkeypatch, *ips)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    for session_id in ("s1", "session-2", "session-3"):
        expected: Final = _ranked_session_ips(session_id)
        actual: Final = tuple(
            httpx.URL(
                _api_base(
                    discovery.resolve_deployment(
                        _deployment(),
                        {"metadata": {"session_id": session_id, "request_retry_count": retry_count}},
                    )
                )
            ).host
            for retry_count in range(len(ips))
        )
        assert actual == expected

    large_ips: Final = tuple(f"10.1.0.{index}" for index in range(1, 101))
    _stub_sync_dns(monkeypatch, *large_ips)
    large_discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    large_session_id: Final = "x" * (1024 * 1024)

    result: Final = large_discovery.resolve_deployment(
        _deployment(),
        {"metadata": {"session_id": large_session_id}},
    )

    assert httpx.URL(_api_base(result)).host in large_ips


def test_session_affinity_keeps_its_pod_ranking_when_blake2b_is_refused_for_security_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The FIPS image's Python refuses BLAKE2b unless the caller says it is not used for security."""
    ips: Final = ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    session_ids: Final = ("s1", "session-2", "session-3")
    expected: Final = {session_id: _ranked_session_ips(session_id) for session_id in session_ids}
    blake2b: Final = hashlib.blake2b

    def refused_for_security(data: bytes = b"", *, usedforsecurity: bool = True, **kwargs: object) -> object:
        if usedforsecurity:
            raise ValueError("blake2b is blocked when usedforsecurity=True")
        return blake2b(data, usedforsecurity=False, **kwargs)  # pyright: ignore[reportArgumentType]  # forwards blake2b's own keywords

    monkeypatch.setattr(hashlib, "blake2b", refused_for_security)
    _stub_sync_dns(monkeypatch, *ips)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    def hosts(session_id: str) -> tuple[str, ...]:
        return tuple(
            httpx.URL(
                _api_base(
                    discovery.resolve_deployment(
                        _deployment(), {"metadata": {"session_id": session_id, "request_retry_count": retry_count}}
                    )
                )
            ).host
            for retry_count in range(len(ips))
        )

    assert {session_id: hosts(session_id) for session_id in session_ids} == expected


def test_session_hash_ranking_hashes_the_prefix_once_per_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    ips: Final = ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    session: Final = "session-é" * 1024
    expected: Final = _ranked_session_ips(session)[0]
    _stub_sync_dns(monkeypatch, *ips)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    blake2b: Final = Mock(wraps=hashlib.blake2b)
    monkeypatch.setattr(hashlib, "blake2b", blake2b)

    resolved, reservation = discovery.resolve_attempt(
        _deployment(), {"metadata": {"session_id": session}}, "attempt", None
    )

    assert reservation is not None
    assert httpx.URL(_api_base(resolved)).host == expected
    assert [entry.args for entry in blake2b.call_args_list] == [(f"{session}\x00".encode(),)] * 2


def _request_body(content: bytes) -> Mapping[str, object]:
    body: Final = json.loads(content)
    assert isinstance(body, dict)
    return cast(Mapping[str, object], body)


def _cache_async_client(router: Router) -> AsyncOpenAI:
    client: Final = AsyncOpenAI(api_key="fake", base_url=_SERVICE_URL)
    router.cache.set_cache(key="registered-id_async_client", value=client, local_only=True)
    return client


def _cache_sync_client(router: Router) -> OpenAI:
    client: Final = OpenAI(api_key="fake", base_url=_SERVICE_URL)
    router.cache.set_cache(key="registered-id_client", value=client, local_only=True)
    return client


async def _router_acompletion(router: Router, **request_kwargs: object) -> None:
    await router.acompletion(
        model="gpu-model",
        messages=[{"role": "user", "content": "hello"}],
        **request_kwargs,
    )


def _router_completion(router: Router, **request_kwargs: object) -> None:
    router.completion(
        model="gpu-model",
        messages=[{"role": "user", "content": "hello"}],
        **request_kwargs,
    )


def test_sync_resolution_round_robins_sorted_ips_without_mutating_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original: Final = _deployment()
    before: Final = copy.deepcopy(original)
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        assert type == socket.SOCK_STREAM
        return _records("10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=30,
        proxy_environment=_empty_proxy_environment,
    )

    results: Final = tuple(discovery.resolve_deployment(original) for _ in range(3))

    assert tuple(_api_base(result) for result in results) == (
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.2:8000/v1",
        "http://10.0.0.3:8000/v1",
    )
    assert original == before
    assert results[0] is not original
    assert results[0]["model_info"] is original["model_info"]


@pytest.mark.asyncio
async def test_async_resolution_round_robins_sorted_ips_and_preserves_url_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original: Final = _deployment(api_base=f"{_SERVICE_URL}/custom?version=1")
    before: Final = copy.deepcopy(original)
    loop: Final = asyncio.get_running_loop()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return _records("10.0.0.3", "10.0.0.1", "10.0.0.2", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=30,
        proxy_environment=_empty_proxy_environment,
    )

    results: Final = (
        await discovery.async_resolve_deployment(original),
        await discovery.async_resolve_deployment(original),
        await discovery.async_resolve_deployment(original),
    )

    assert tuple(_api_base(result) for result in results) == (
        "http://10.0.0.1:8000/v1/custom?version=1",
        "http://10.0.0.2:8000/v1/custom?version=1",
        "http://10.0.0.3:8000/v1/custom?version=1",
    )
    assert original == before
    assert results[0] is not original
    assert results[0]["model_info"] is original["model_info"]


def test_refresh_reuses_cached_set_until_interval_then_uses_new_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock: Final = _clock((10.0, 10.0, 14.99, 15.0, 15.0))
    responses: Final = iter((_records("10.0.0.1", "10.0.0.2"), _records("10.0.0.3")))
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return list(next(responses))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )

    first: Final = _api_base(discovery.resolve_deployment(_deployment()))
    cached: Final = _api_base(discovery.resolve_deployment(_deployment()))
    refreshed: Final = _api_base(discovery.resolve_deployment(_deployment()))

    assert (first, cached, refreshed) == (
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.2:8000/v1",
        "http://10.0.0.3:8000/v1",
    )
    assert next(lookups) == 2


def test_refresh_carries_round_robin_cursor_into_new_ip_set(monkeypatch: pytest.MonkeyPatch) -> None:
    clock: Final = _clock((0.0, 0.0, 5.0, 5.0))
    responses: Final = iter((_records("10.0.0.1", "10.0.0.2", "10.0.0.3"), _records("10.0.0.4", "10.0.0.5")))

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return list(next(responses))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )

    first: Final = _api_base(discovery.resolve_deployment(_deployment()))
    refreshed: Final = _api_base(discovery.resolve_deployment(_deployment()))

    assert (first, refreshed) == ("http://10.0.0.1:8000/v1", "http://10.0.0.5:8000/v1")


def test_idle_cache_eviction_restarts_round_robin_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    clock: Final = _clock((0.0, 0.0, 0.0, 11.0, 11.0))
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        idle_eviction_seconds=10,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )

    first: Final = _api_base(discovery.resolve_deployment(_deployment()))
    second: Final = _api_base(discovery.resolve_deployment(_deployment()))
    after_eviction: Final = _api_base(discovery.resolve_deployment(_deployment()))

    assert (first, second, after_eviction) == (
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.2:8000/v1",
        "http://10.0.0.1:8000/v1",
    )
    assert next(lookups) == 2


def test_active_pod_set_survives_idle_eviction_when_refresh_interval_is_longer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_values: Final = iter(chain((0.0, 0.0, 200.0, 400.0, 550.0), repeat(550.0)))

    def clock() -> float:
        return next(clock_values)

    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=600,
        idle_eviction_seconds=300,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )

    api_bases: Final = tuple(_api_base(discovery.resolve_deployment(_deployment())) for _ in range(4))

    assert api_bases == (
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.2:8000/v1",
        "http://10.0.0.3:8000/v1",
        "http://10.0.0.1:8000/v1",
    )
    assert next(lookups) == 1


def test_slow_dns_refresh_does_not_move_last_use_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    clock_values: Final = iter(chain((0.0, 250.0), repeat(500.0)))

    def clock() -> float:
        return next(clock_values)

    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=600,
        idle_eviction_seconds=300,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )

    api_bases: Final = tuple(_api_base(discovery.resolve_deployment(_deployment())) for _ in range(2))

    assert api_bases == ("http://10.0.0.1:8000/v1", "http://10.0.0.2:8000/v1")
    assert next(lookups) == 1


def test_proxy_bypassing_only_service_hostname_keeps_api_base_and_warns_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_proxy_environment(".svc.cluster.local"))
    original: Final = _deployment()

    with caplog.at_level(logging.WARNING):
        first: Final = discovery.resolve_deployment(original)
        second: Final = discovery.resolve_deployment(original)

    assert first is original
    assert second is original
    assert _api_base(first) == _SERVICE_URL
    assert sum("NO_PROXY exempts it but not its pod IPs" in record.getMessage() for record in caplog.records) == 1


def test_port_qualified_no_proxy_service_keeps_api_base_and_warns_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(
        proxy_environment=_proxy_environment("vllm-headless.ns.svc.cluster.local:8000")
    )
    original: Final = _deployment()

    with caplog.at_level(logging.WARNING):
        result: Final = discovery.resolve_deployment(original)

    assert result is original
    assert _api_base(result) == _SERVICE_URL
    assert sum("NO_PROXY exempts it but not its pod IPs" in record.getMessage() for record in caplog.records) == 1


def test_port_qualified_no_proxy_service_and_pod_substitutes_pod_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(
        proxy_environment=_proxy_environment("vllm-headless.ns.svc.cluster.local:8000,10.244.1.3:8000")
    )

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == "http://10.244.1.3:8000/v1"


def test_port_qualified_no_proxy_other_service_port_substitutes_pod_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(
        proxy_environment=_proxy_environment("vllm-headless.ns.svc.cluster.local:9000")
    )

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == "http://10.244.1.3:8000/v1"


def test_proxy_with_pod_cidr_in_no_proxy_keeps_service_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_proxy_environment(".svc.cluster.local,10.244.0.0/16"))

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == _SERVICE_URL


def test_proxy_with_exact_pod_ip_in_no_proxy_keeps_pod_ip_substitution(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_proxy_environment(".svc.cluster.local,10.244.1.3"))

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == "http://10.244.1.3:8000/v1"


def test_proxy_with_empty_no_proxy_keeps_pod_ip_substitution(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_proxy_environment(""))

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == "http://10.244.1.3:8000/v1"


def test_empty_proxy_environment_keeps_pod_ip_substitution(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.244.1.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == "http://10.244.1.3:8000/v1"


@pytest.mark.parametrize("no_pods_errno", _NO_POD_ERRNOS)
def test_authoritative_no_pods_uses_service_url_and_transient_failure_keeps_cached_pods(
    monkeypatch: pytest.MonkeyPatch, no_pods_errno: int
) -> None:
    clock: Final = _clock((0.0, 0.0, 0.0, 0.0, 5.0, 5.0))
    missing: Final = _deployment()
    no_pod_lookups: Final = count()

    def missing_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(no_pod_lookups)
        raise socket.gaierror(no_pods_errno, "missing")

    monkeypatch.setattr(socket, "getaddrinfo", missing_getaddrinfo)
    discovery_without_pods: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )

    assert discovery_without_pods.resolve_deployment(missing) is missing
    assert discovery_without_pods.resolve_deployment(missing) is missing
    assert _api_base(missing) == _SERVICE_URL
    assert next(no_pod_lookups) == 1

    responses: Final = iter((_records("10.0.0.4"), socket.gaierror(socket.EAI_AGAIN, "temporary")))

    def transient_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        response: Final = next(responses)
        if isinstance(response, socket.gaierror):
            raise response
        return list(response)

    monkeypatch.setattr(socket, "getaddrinfo", transient_getaddrinfo)
    discovery_with_pods: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )
    first: Final = _api_base(discovery_with_pods.resolve_deployment(_deployment()))
    after_failure: Final = _api_base(discovery_with_pods.resolve_deployment(_deployment()))

    assert (first, after_failure) == ("http://10.0.0.4:8000/v1", "http://10.0.0.4:8000/v1")


@pytest.mark.parametrize(
    ("api_base", "flag"),
    (
        pytest.param(_SERVICE_URL, None, id="flag-absent"),
        pytest.param(_SERVICE_URL, False, id="flag-false"),
        pytest.param("https://vllm-headless.ns.svc.cluster.local:8000/v1", True, id="https"),
        pytest.param("http://10.0.0.9:8000/v1", True, id="ip-literal"),
        pytest.param("http://[zzzz]", True, id="malformed-url"),
    ),
)
def test_unsupported_deployments_are_returned_unchanged_without_dns(
    monkeypatch: pytest.MonkeyPatch, api_base: str, flag: bool | None
) -> None:
    deployment: Final = _deployment(api_base=api_base, kubernetes_pod_discovery=flag)
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return []

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    assert discovery.resolve_deployment(deployment) is deployment
    assert next(lookups) == 0


@pytest.mark.asyncio
async def test_non_mapping_deployments_are_returned_unchanged() -> None:
    deployment: Final = object()
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    assert discovery.resolve_deployment(deployment) is deployment
    assert await discovery.async_resolve_deployment(deployment) is deployment


def test_https_discovery_warning_is_emitted_once_per_host(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    deployment: Final = _deployment(api_base="https://vllm-headless.ns.svc.cluster.local:8000/v1")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    results: Final = (
        discovery.resolve_deployment(deployment),
        discovery.resolve_deployment(deployment),
    )
    warnings: Final = tuple(
        record
        for record in caplog.records
        if "Kubernetes pod discovery is disabled for HTTPS host" in record.getMessage()
    )

    assert results == (deployment, deployment)
    assert all(result is deployment for result in results)
    assert len(warnings) == 1


def test_ipv6_pod_address_is_bracketed_in_url(monkeypatch: pytest.MonkeyPatch) -> None:
    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("2001:db8::2")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    result: Final = discovery.resolve_deployment(_deployment())

    assert _api_base(result) == "http://[2001:db8::2]:8000/v1"


def test_transient_dns_failure_on_cold_cache_waits_for_the_refresh_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    clock: Final = _clock((0.0, 0.0, 1.0, 6.0, 6.0, 6.0, 6.0, 6.0))
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        raise socket.gaierror(socket.EAI_AGAIN, "temporary")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )
    deployment: Final = _deployment()

    within_interval: Final = tuple(discovery.resolve_deployment(deployment) for _ in range(2))
    lookups_within_interval: Final = next(lookups)
    after_interval: Final = discovery.resolve_deployment(deployment)

    assert all(result is deployment for result in within_interval)
    assert after_interval is deployment
    assert (lookups_within_interval, next(lookups)) == (1, 3)


def test_slow_sync_dns_lookup_falls_back_to_the_service_url_within_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release: Final = threading.Event()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        release.wait()
        return _records("10.0.0.1", port=int(port or 8000))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, dns_timeout_seconds=0.01)
    deployment: Final = _deployment()

    during_slow_lookup: Final = discovery.resolve_deployment(deployment)
    release.set()

    assert during_slow_lookup is deployment
    assert _api_base(during_slow_lookup) == _SERVICE_URL


@pytest.mark.asyncio
async def test_slow_async_dns_lookup_falls_back_to_the_service_url_within_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release: Final = asyncio.Event()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        await release.wait()
        return _records("10.0.0.1", port=int(port or 8000))

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, dns_timeout_seconds=0.01)
    deployment: Final = _deployment()

    during_slow_lookup: Final = await discovery.async_resolve_deployment(deployment)
    release.set()

    assert during_slow_lookup is deployment
    assert _api_base(during_slow_lookup) == _SERVICE_URL


def _stuck_then_ten_clock() -> Callable[[], float]:
    ticks: Final = chain((0.0, 0.0), repeat(10.0))

    def monotonic() -> float:
        return next(ticks)

    return monotonic


def test_timed_out_sync_lookup_is_not_resubmitted_and_its_late_pods_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    release: Final = threading.Event()
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        release.wait()
        return _records("10.0.0.1", port=int(port or 8000))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    dns_executor: Final = ThreadPoolExecutor(max_workers=1)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=_stuck_then_ten_clock(),
        proxy_environment=_empty_proxy_environment,
        dns_timeout_seconds=0.01,
        dns_executor=dns_executor,
    )
    deployment: Final = _deployment()

    timed_out: Final = discovery.resolve_deployment(deployment)
    after_interval: Final = discovery.resolve_deployment(deployment)
    release.set()
    dns_executor.shutdown(wait=True)
    late: Final = _api_base(discovery.resolve_deployment(deployment))

    assert (timed_out is deployment, after_interval is deployment) == (True, True)
    assert late == "http://10.0.0.1:8000/v1"
    assert next(lookups) == 1


@pytest.mark.asyncio
async def test_timed_out_async_lookup_is_not_resubmitted_and_its_late_pods_are_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release: Final = asyncio.Event()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        await release.wait()
        return _records("10.0.0.1", port=int(port or 8000))

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=_stuck_then_ten_clock(),
        proxy_environment=_empty_proxy_environment,
        dns_timeout_seconds=0.01,
    )
    deployment: Final = _deployment()

    timed_out: Final = await discovery.async_resolve_deployment(deployment)
    after_interval: Final = await discovery.async_resolve_deployment(deployment)
    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
    late: Final = _api_base(await discovery.async_resolve_deployment(deployment))

    assert (timed_out is deployment, after_interval is deployment) == (True, True)
    assert late == "http://10.0.0.1:8000/v1"
    assert next(lookups) == 1


def test_late_authoritative_no_pods_after_a_timed_out_refresh_clears_the_cached_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release: Final = threading.Event()
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        if next(lookups) == 0:
            return _records("10.0.0.1", port=int(port or 8000))
        release.wait()
        raise socket.gaierror(socket.EAI_NONAME, "gone")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    dns_executor: Final = ThreadPoolExecutor(max_workers=1)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=_stuck_then_ten_clock(),
        proxy_environment=_empty_proxy_environment,
        dns_timeout_seconds=0.01,
        dns_executor=dns_executor,
    )
    deployment: Final = _deployment()

    first: Final = _api_base(discovery.resolve_deployment(deployment))
    during_timed_out_refresh: Final = _api_base(discovery.resolve_deployment(deployment))
    release.set()
    dns_executor.shutdown(wait=True)
    after_late_no_pods: Final = discovery.resolve_deployment(deployment)

    assert (first, during_timed_out_refresh) == ("http://10.0.0.1:8000/v1", "http://10.0.0.1:8000/v1")
    assert after_late_no_pods is deployment
    assert next(lookups) == 2


@pytest.mark.asyncio
async def test_cancelled_request_does_not_resubmit_the_lookup_it_abandoned(monkeypatch: pytest.MonkeyPatch) -> None:
    release: Final = asyncio.Event()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        await release.wait()
        return _records("10.0.0.1", port=int(port or 8000))

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=_stuck_then_ten_clock(),
        proxy_environment=_empty_proxy_environment,
        dns_timeout_seconds=60,
    )
    deployment: Final = _deployment()

    disconnected: Final = asyncio.create_task(discovery.async_resolve_deployment(deployment))
    for _ in range(3):
        await asyncio.sleep(0)
    disconnected.cancel()
    cancelled: Final = await asyncio.gather(disconnected, return_exceptions=True)
    after_interval: Final = await discovery.async_resolve_deployment(deployment)
    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
    late: Final = _api_base(await discovery.async_resolve_deployment(deployment))

    assert isinstance(cancelled[0], asyncio.CancelledError)
    assert after_interval is deployment
    assert late == "http://10.0.0.1:8000/v1"
    assert next(lookups) == 1


def _ipv4_only_host_records(port: int, flags: int) -> list[_AddrInfo]:
    """A resolver on a host with no IPv6 address: dual-stack records only when AI_ADDRCONFIG is absent."""
    if flags & socket.AI_ADDRCONFIG:
        return _records("10.0.0.1", "10.0.0.2", port=port)
    return _records("10.0.0.1", "fd00::1", "10.0.0.2", "fd00::2", port=port)


def test_dual_stack_service_on_ipv4_only_host_rotates_only_ipv4_pods(monkeypatch: pytest.MonkeyPatch) -> None:
    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _ipv4_only_host_records(int(port or 8000), flags)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    hosts: Final = tuple(httpx.URL(_api_base(discovery.resolve_deployment(_deployment()))).host for _ in range(4))

    assert hosts == ("10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2")


@pytest.mark.asyncio
async def test_dual_stack_service_on_ipv4_only_host_rotates_only_ipv4_pods_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _ipv4_only_host_records(int(port or 8000), flags)

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    hosts: Final = tuple(
        [httpx.URL(_api_base(await discovery.async_resolve_deployment(_deployment()))).host for _ in range(4)]
    )

    assert hosts == ("10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2")


@pytest.mark.asyncio
async def test_concurrent_async_refresh_uses_cached_ips_while_refresh_is_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock: Final = _clock((0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0))
    loop: Final = asyncio.get_running_loop()
    refresh_started: Final = asyncio.Event()
    finish_refresh: Final = asyncio.Event()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        lookup_number: Final = next(lookups)
        if lookup_number == 0:
            return _records("10.0.0.1", port=int(port or 0))
        if lookup_number > 1:
            return _records("10.0.0.3", port=int(port or 0))
        refresh_started.set()
        await finish_refresh.wait()
        return _records("10.0.0.2", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )
    first: Final = _api_base(await discovery.async_resolve_deployment(_deployment()))
    refresh_task: Final = asyncio.create_task(discovery.async_resolve_deployment(_deployment()))
    await refresh_started.wait()
    concurrent: Final = _api_base(await discovery.async_resolve_deployment(_deployment()))
    finish_refresh.set()
    refreshed: Final = _api_base(await refresh_task)

    assert (first, concurrent, refreshed) == (
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.2:8000/v1",
    )
    assert next(lookups) == 2


@pytest.mark.parametrize("cache_existing", (False, True), ids=("cold-cache", "stale-cache"))
def test_concurrent_sync_refresh_uses_cached_ips_or_service_url_while_in_flight(
    monkeypatch: pytest.MonkeyPatch,
    cache_existing: bool,
) -> None:
    ticks: Final = (0.0, 0.0, 5.0, 5.0, 5.0) if cache_existing else (0.0, 0.0, 0.0)
    clock: Final = _clock(ticks)
    refresh_started: Final = threading.Event()
    finish_refresh: Final = threading.Event()
    lookups: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        lookup_number: Final = next(lookups)
        if cache_existing and lookup_number == 0:
            return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))
        refresh_started.set()
        assert finish_refresh.wait(timeout=3)
        return _records("10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=5,
        clock=clock,
        proxy_environment=_empty_proxy_environment,
    )
    if cache_existing:
        assert _api_base(discovery.resolve_deployment(_deployment())) == "http://10.0.0.1:8000/v1"

    refresh_result: Final = Future[dict[str, object]]()

    def refresh() -> None:
        refresh_result.set_result(discovery.resolve_deployment(_deployment()))

    thread: Final = threading.Thread(target=refresh, daemon=True)
    thread.start()
    try:
        assert refresh_started.wait(timeout=2)
        concurrent: Final = discovery.resolve_deployment(_deployment())
        assert _api_base(concurrent) == ("http://10.0.0.2:8000/v1" if cache_existing else _SERVICE_URL)
        assert next(lookups) == (2 if cache_existing else 1)
    finally:
        finish_refresh.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert _api_base(refresh_result.result(timeout=2)) == "http://10.0.0.3:8000/v1"


@pytest.mark.asyncio
async def test_router_sends_pod_hosts_without_forwarding_discovery_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    async_lookups: Final = count()
    sync_lookups: Final = count()

    async def async_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(async_lookups)
        return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))

    def sync_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(sync_lookups)
        return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", async_getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", sync_getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(
            url__regex=re.compile(
                r"http://(?:10\.0\.0\.1|10\.0\.0\.2|vllm-headless\.ns\.svc\.cluster\.local):8000/v1/chat/completions"
            )
        ).mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        _clear_proxy_environment(monkeypatch)
        discovery_enabled_router: Final = Router(model_list=[_deployment()])
        control_router: Final = Router(model_list=[_deployment(kubernetes_pod_discovery=None)])
        cached_async_client: Final = AsyncOpenAI(api_key="fake", base_url=_SERVICE_URL)
        cached_sync_client: Final = OpenAI(api_key="fake", base_url=_SERVICE_URL)
        discovery_enabled_router.cache.set_cache(
            key="registered-id_async_client",
            value=cached_async_client,
            local_only=True,
        )
        discovery_enabled_router.cache.set_cache(
            key="registered-id_client",
            value=cached_sync_client,
            local_only=True,
        )
        for _ in range(4):
            await discovery_enabled_router.acompletion(
                model="gpu-model", messages=[{"role": "user", "content": "hello"}]
            )
        discovery_enabled_router.completion(model="gpu-model", messages=[{"role": "user", "content": "hello"}])
        await control_router.acompletion(model="gpu-model", messages=[{"role": "user", "content": "hello"}])

        hosts: Final = tuple(call.request.url.host for call in route.calls)
        bodies: Final = tuple(_request_body(call.request.content) for call in route.calls)
        await cached_async_client.close()
        cached_sync_client.close()

    assert hosts == (
        "10.0.0.1",
        "10.0.0.2",
        "10.0.0.1",
        "10.0.0.2",
        "10.0.0.1",
        "vllm-headless.ns.svc.cluster.local",
    )
    assert all("kubernetes_pod_discovery" not in body for body in bodies)
    # The router's discovery resolves the service once; the sync call reuses the cached pod set.
    assert (next(async_lookups), next(sync_lookups)) == (1, 0)


@pytest.mark.asyncio
async def test_router_session_requests_stick_to_one_pod_for_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    async_lookups: Final = count()
    sync_lookups: Final = count()

    async def async_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(async_lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    def sync_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(sync_lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", async_getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", sync_getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        async_router: Final = Router(model_list=[_deployment()])
        sync_router: Final = Router(model_list=[_deployment()])
        async_client: Final = _cache_async_client(async_router)
        sync_client: Final = _cache_sync_client(sync_router)
        for _ in range(6):
            await _router_acompletion(async_router, metadata={"session_id": "s1"})
        for _ in range(6):
            _router_completion(sync_router, metadata={"session_id": "s1"})
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await async_client.close()
        sync_client.close()

    assert len(set(hosts[:6])) == 1
    assert len(set(hosts[6:])) == 1
    assert next(async_lookups) == 1
    assert next(sync_lookups) == 1


@pytest.mark.asyncio
async def test_router_new_sessions_avoid_busy_pods_without_moving_existing_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    started: Final = asyncio.Event()
    unblocked: Final = asyncio.Event()
    primary: Final = _ranked_session_ips("busy")[0]
    same_primary: Final = tuple(session for i in range(50) if _ranked_session_ips(session := f"new-{i}")[0] == primary)
    fresh, after_release = same_primary[:2]
    hosts: Final[list[str]] = []  # mutable-ok: capture request arrival order before responses finish

    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    async def respond(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if not started.is_set():
            started.set()
            await unblocked.wait()
        return httpx.Response(200, json=_CHAT_RESPONSE, request=request)

    monkeypatch.setattr(loop, "getaddrinfo", dns)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_transport:
        _ = mock_transport.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=respond)
        router: Final = Router(model_list=[_deployment()])
        task: Final = asyncio.create_task(_router_acompletion(router, metadata={"session_id": "busy"}))
        try:
            await asyncio.wait_for(started.wait(), 5)
            await _router_acompletion(router, metadata={"session_id": fresh})
            await _router_acompletion(router, metadata={"session_id": "busy"})
            await _router_acompletion(router, metadata={"session_id": fresh})
        finally:
            unblocked.set()
            await task
        await _router_acompletion(router, metadata={"session_id": after_release})

    alternative: Final = _ranked_session_ips(fresh)[1]
    assert tuple(hosts) == (primary, alternative, primary, alternative, primary)


class _GeminiPodStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]}\n\n'

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("close", "exhaustion"))
async def test_async_generate_content_counts_until_the_stream_ends(monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    loop: Final = asyncio.get_running_loop()
    primary: Final = _ranked_session_ips("held")[0]
    fresh, after = tuple(session for i in range(50) if _ranked_session_ips(session := f"new-{i}")[0] == primary)[:2]
    body: Final = _GeminiPodStream()

    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(loop, "getaddrinfo", dns)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    gemini: Final = {
        "model_name": "gemini-group",
        "litellm_params": {
            "model": "gemini/gemini-2.0-flash",
            "api_base": _SERVICE_URL,
            "api_key": "fake",
            "kubernetes_pod_discovery": True,
        },
        "model_info": {"id": "gemini-id"},
    }
    router: Final = Router(model_list=[_deployment(), gemini], num_retries=0)
    with respx.mock(assert_all_called=True) as transport:
        generate: Final = transport.post(url__regex=r"http://10\.0\.0\.[123]:8000/.*:streamGenerateContent").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
        )
        chat: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).respond(200, json=_CHAT_RESPONSE)
        stream: Final = await router.agenerate_content_stream(
            model="gemini-group", contents=[{"parts": [{"text": "hi"}]}], litellm_metadata={"session_id": "held"}
        )
        assert isinstance(stream, AsyncGoogleGenAIGenerateContentStreamingIterator)
        try:
            await _router_acompletion(router, metadata={"session_id": fresh})
            if end == "exhaustion":
                assert len([frame async for frame in stream]) == 1
            else:
                await aclose_if_supported(stream)
            await _router_acompletion(router, metadata={"session_id": after})
        finally:
            await aclose_if_supported(stream)

    assert tuple(call.request.url.host for call in (*generate.calls, *chat.calls)) == (
        primary,
        _ranked_session_ips(fresh)[1],
        primary,
    )
    assert body.closed


@pytest.mark.parametrize("end", ("close", "exhaustion", "failure"))
def test_sync_responses_counts_until_the_stream_ends(monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    primary: Final = _ranked_session_ips("held")[0]
    fresh, after = tuple(session for i in range(50) if _ranked_session_ips(session := f"new-{i}")[0] == primary)[:2]
    finished: Final = json.dumps(
        {
            "type": "response.completed",
            "sequence_number": 0,
            "response": {"id": "resp-1", "object": "response", "created_at": 1, "model": "my-model", "output": []},
        }
    )

    def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(socket, "getaddrinfo", dns)
    _clear_proxy_environment(monkeypatch)
    router: Final = Router(model_list=[_deployment()], num_retries=0)
    with respx.mock(assert_all_called=True) as transport:
        responses: Final = transport.post(url__regex=_THREE_POD_RESPONSES_PATTERN).respond(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {finished}\n\ndata: [DONE]\n\n" if end == "exhaustion" else "data: [DONE]\n\n",
        )
        chat: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).respond(200, json=_CHAT_RESPONSE)
        stream: Final = router.responses(model="gpu-model", input="hello", stream=True, metadata={"session_id": "held"})
        assert isinstance(stream, SyncResponsesAPIStreamingIterator)
        try:
            _router_completion(router, metadata={"session_id": fresh})
            if end == "exhaustion":
                assert [event.type for event in stream] == ["response.completed"]
            elif end == "failure":
                with pytest.raises(MidStreamFallbackError) as error:
                    next(stream)
                assert "before any terminal event" in str(error.value.original_exception)
            else:
                stream.close()
            _router_completion(router, metadata={"session_id": after})
        finally:
            stream.close()
    assert tuple(call.request.url.host for call in (*responses.calls, *chat.calls)) == (
        primary,
        _ranked_session_ips(fresh)[1],
        primary,
    )


class _DrainingResponsesBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.waiting: Final = asyncio.Event()
        self.finish: Final = asyncio.Event()
        self.closed: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield (
            b'data: {"type":"response.output_text.delta","sequence_number":0,'
            b'"item_id":"msg","output_index":0,"content_index":0,"delta":"hi"}\n\n'
        )
        self.waiting.set()
        await self.finish.wait()
        yield (
            b'data: {"type":"response.completed","sequence_number":1,"response":'
            b'{"id":"resp-1","object":"response","created_at":1,"model":"my-model","output":[]}}\n\n'
        )

    async def aclose(self) -> None:
        self.closed.set()


class _PendingImageBody(httpx.AsyncByteStream):
    def __init__(self, partial: bytes, completed: bytes) -> None:
        self.partial: Final = partial
        self.completed: Final = completed
        self.reading: Final = asyncio.Event()
        self.finish: Final = asyncio.Event()
        self.closed: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.partial
        self.reading.set()
        await self.finish.wait()
        yield self.completed

    async def aclose(self) -> None:
        self.closed.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_async", "end"),
    ((True, "close"), (False, "close"), (True, "exhaustion"), (False, "exhaustion"), (True, "cancel")),
)
async def test_routed_image_stream_preserves_its_type_and_lease(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, end: str
) -> None:
    primary: Final = _ranked_session_ips("held")[0]
    fresh, after = tuple(session for i in range(50) if _ranked_session_ips(session := f"image-{i}")[0] == primary)[:2]
    completed: Final = (
        b'data: {"type":"image_generation.completed","created_at":1,"size":"1024x1024",'
        b'"quality":"low","background":"opaque","output_format":"png","b64_json":"AQ=="}\n\n'
    )
    partial: Final = (
        b'data: {"type":"image_generation.partial_image","created_at":1,"size":"1024x1024","quality":"low",'
        b'"background":"opaque","output_format":"png","b64_json":"AQ==","partial_image_index":0}\n\n'
    )
    body: Final = _PendingImageBody(partial, completed)

    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    def respond(request: httpx.Request) -> httpx.Response:
        if _request_body(request.content).get("stream") is True:
            if end == "cancel":
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=completed,
            )
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "AQ=="}]})

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    router: Final = Router(model_list=[_deployment(model="openai/gpt-image-1")], num_retries=0)
    image_path: Final = re.compile(r"http://10\.0\.0\.[123]:8000/v1/images/generations")
    with respx.mock(assert_all_called=True) as transport:
        route: Final = transport.post(url__regex=image_path).mock(side_effect=respond)
        if is_async:
            stream: Final = await router.aimage_generation(
                model="gpu-model", prompt="A red circle", stream=True, metadata={"session_id": "held"}
            )
            assert isinstance(stream, AsyncImageStream)
            _ = await router.aimage_generation(model="gpu-model", prompt="A red circle", metadata={"session_id": fresh})
            if end == "close":
                await stream.aclose()
            elif end == "cancel":
                _ = await anext(stream)
                pending: Final = asyncio.create_task(anext(stream))
                await asyncio.wait_for(body.reading.wait(), 5)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert not body.closed.is_set()
                body.finish.set()
                await stream.aclose()
                assert body.closed.is_set()
            else:
                assert len([event async for event in stream]) == 1
            _ = await router.aimage_generation(model="gpu-model", prompt="A red circle", metadata={"session_id": after})
        else:
            sync_stream: Final = router.image_generation(
                model="gpu-model", prompt="A red circle", stream=True, metadata={"session_id": "held"}
            )
            assert isinstance(sync_stream, ImageStream)
            _ = router.image_generation(model="gpu-model", prompt="A red circle", metadata={"session_id": fresh})
            if end == "close":
                sync_stream.close()
            else:
                assert len(tuple(sync_stream)) == 1
            _ = router.image_generation(model="gpu-model", prompt="A red circle", metadata={"session_id": after})
    assert tuple(call.request.url.host for call in route.calls) == (primary, _ranked_session_ips(fresh)[1], primary)


class _HandoffUsageHandle(FakeUsageHandle):
    def __init__(self, cancel: bool) -> None:
        super().__init__(redis={})
        self.reading: Final = asyncio.Event()
        self._cancel: Final = cancel

    def get_many(self, counters: Sequence[UsageCounter]) -> asyncio.Future[list[float | None]]:
        if self.reading.is_set():
            return super().get_many(counters)
        self.reading.set()
        pending: Final = asyncio.get_running_loop().create_future()
        if not self._cancel:
            pending.set_exception(RuntimeError("usage read failed"))
        return pending


class _SyncHandoffUsageHandle(FakeUsageHandle):
    _failed: bool = False

    def increment_deployment_sync(
        self, deployment_id: str, model: str | None, minute: str, tokens: float, requests: int
    ) -> None:
        self.increment_sync(UsageCounter("global_router", deployment_id, model, minute, "tpm"), tokens, 60)
        self.increment_sync(UsageCounter("global_router", deployment_id, model, minute, "rpm"), requests, 60)

    def get_many_sync(self, counters: Sequence[UsageCounter]) -> list[float | None]:
        if not self._failed:
            self._failed = True
            raise RuntimeError("usage read failed")
        return super().get_many_sync(counters)


_CHAT_FIRST_CHUNK: Final = (
    b'data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1,"model":"my-model",'
    b'"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
)


class _SyncChatBody(httpx.SyncByteStream):
    closed: bool = False

    def __iter__(self) -> Iterator[bytes]:
        yield _CHAT_FIRST_CHUNK

    def close(self) -> None:
        self.closed = True


class _AsyncChatBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _CHAT_FIRST_CHUNK
        await self.closed.wait()

    async def aclose(self) -> None:
        self.closed.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (True, False), ids=("async-close", "sync-aclose"))
async def test_routed_chat_cross_mode_close_releases_its_lease(monkeypatch: pytest.MonkeyPatch, is_async: bool) -> None:
    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    router: Final = Router(model_list=[_deployment()], num_retries=0)
    primary: Final = _ranked_session_ips("held")[0]
    fresh: Final = next(session for i in range(50) if _ranked_session_ips(session := f"chat-close-{i}")[0] == primary)
    async_body: Final = _AsyncChatBody()
    sync_body: Final = _SyncChatBody()
    with respx.mock(assert_all_called=True) as transport:
        route: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=[
                httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=async_body if is_async else sync_body
                ),
                httpx.Response(200, json=_CHAT_RESPONSE),
            ]
        )
        request: Final = {
            "model": "gpu-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "metadata": {"session_id": "held"},
        }
        if is_async:
            stream: Final = await router.acompletion(**request)
            assert isinstance(stream, CustomStreamWrapper)
            stream.close()
            await stream.aclose()
            await _router_acompletion(router, metadata={"session_id": fresh})
            assert async_body.closed.is_set()
        else:
            sync_stream: Final = router.completion(**request)
            assert isinstance(sync_stream, CustomStreamWrapper)
            await sync_stream.aclose()
            _router_completion(router, metadata={"session_id": fresh})
            assert sync_body.closed
    assert tuple(call.request.url.host for call in route.calls) == (primary, primary)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (True, False), ids=("async", "sync"))
@pytest.mark.parametrize("stream", (True, False), ids=("stream", "buffered"))
async def test_cached_chat_replay_does_not_hold_a_pod_reservation(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, stream: bool
) -> None:
    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    cache: Final = Cache()
    monkeypatch.setattr(litellm, "cache", cache)
    key: Final = "cached-chat-replay"
    cache.add_cache(_CHAT_RESPONSE, cache_key=key)
    router: Final = Router(model_list=[_deployment()], num_retries=0, cache_responses=True)
    primary: Final = _ranked_session_ips("held")[0]
    fresh: Final = next(session for i in range(50) if _ranked_session_ips(session := f"cache-{i}")[0] == primary)
    request: Final = {
        "model": "gpu-model",
        "messages": [{"role": "user", "content": "hello"}],
        "cache_key": key,
        "stream": stream,
        "metadata": {"session_id": "held"},
    }
    with respx.mock(assert_all_called=True) as transport:
        route: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).respond(200, json=_CHAT_RESPONSE)
        replay: Final = await router.acompletion(**request) if is_async else router.completion(**request)
        try:
            assert served_from_cache(replay)
            assert isinstance(replay, CustomStreamWrapper) is stream
            assert not route.calls
            if is_async:
                await _router_acompletion(router, metadata={"session_id": fresh})
            else:
                _router_completion(router, metadata={"session_id": fresh})
        finally:
            if isinstance(replay, CustomStreamWrapper):
                if is_async:
                    await replay.aclose()
                else:
                    replay.close()
    assert tuple(call.request.url.host for call in route.calls) == (primary,)


def test_sync_stream_is_closed_when_router_cannot_finish_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    body: Final = _SyncChatBody()
    usage: Final = _SyncHandoffUsageHandle()
    primary: Final = _ranked_session_ips("held")[0]
    fresh: Final = next(session for i in range(50) if _ranked_session_ips(session := f"new-{i}")[0] == primary)
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    _clear_proxy_environment(monkeypatch)
    arguments: Final = router_arguments(model_list=[_deployment(rpm=100)], num_retries=0)
    router: Final = Router.from_config(build_router_config(arguments), UsageHost(usage))
    with respx.mock(assert_all_called=True) as transport:
        chat: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body),
                httpx.Response(200, json=_CHAT_RESPONSE),
            ]
        )
        with pytest.raises(RuntimeError, match="usage read failed"):
            _router_completion(router, stream=True, metadata={"session_id": "held"})
        assert body.closed
        _router_completion(router, metadata={"session_id": fresh})
    assert tuple(call.request.url.host for call in chat.calls) == (primary, primary)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", (True, False), ids=("cancel", "error"))
async def test_async_stream_is_closed_when_router_cannot_finish_handoff(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    body: Final = _DrainingResponsesBody()
    usage: Final = _HandoffUsageHandle(cancel)
    primary: Final = _ranked_session_ips("held")[0]
    fresh: Final = next(session for i in range(50) if _ranked_session_ips(session := f"new-{i}")[0] == primary)

    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    arguments: Final = router_arguments(model_list=[_deployment(rpm=100)], num_retries=0)
    router: Final = Router.from_config(build_router_config(arguments), UsageHost(usage))
    with respx.mock(assert_all_called=True) as transport:
        responses: Final = transport.post(url__regex=_THREE_POD_RESPONSES_PATTERN).mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
        )
        chat: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).respond(200, json=_CHAT_RESPONSE)
        pending: Final = asyncio.ensure_future(
            router.aresponses(model="gpu-model", input="hello", stream=True, metadata={"session_id": "held"})
        )
        if cancel:
            await asyncio.wait_for(usage.reading.wait(), 5)
            assert len(responses.calls) == 1 and not body.closed.is_set()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            with pytest.raises(RuntimeError, match="usage read failed"):
                await pending
        assert body.closed.is_set()
        await _router_acompletion(router, metadata={"session_id": fresh})
    assert tuple(call.request.url.host for call in (*responses.calls, *chat.calls)) == (primary, primary)


@pytest.mark.asyncio
@pytest.mark.parametrize("started", (False, True), ids=("before-read", "cancelled-read"))
async def test_async_responses_counts_until_disconnect_drain_closes_upstream(
    monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    body: Final = _DrainingResponsesBody()
    primary: Final = _ranked_session_ips("held")[0]
    fresh, after = tuple(session for i in range(50) if _ranked_session_ips(session := f"new-{i}")[0] == primary)[:2]

    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    router: Final = Router(model_list=[_deployment()], num_retries=0)
    with respx.mock(assert_all_called=True) as transport:
        responses: Final = transport.post(url__regex=_THREE_POD_RESPONSES_PATTERN).mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
        )
        chat: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).respond(200, json=_CHAT_RESPONSE)
        stream: Final = await router.aresponses(
            model="gpu-model", input="hello", stream=True, metadata={"session_id": "held"}
        )
        assert isinstance(stream, FallbackResponsesStreamWrapper)
        stream.outlive_consumer_until_settled()
        try:
            if started:
                _ = await anext(stream)
                pending: Final = asyncio.ensure_future(anext(stream))
                await asyncio.wait_for(body.waiting.wait(), 5)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            await stream.aclose()
            assert not body.closed.is_set()
            await _router_acompletion(router, metadata={"session_id": fresh})
            body.finish.set()
            assert await stream.settle_after_consumer_left(drain=True)
            assert body.closed.is_set()
            await _router_acompletion(router, metadata={"session_id": after})
        finally:
            await stream.settle_after_consumer_left(drain=False)
    assert tuple(call.request.url.host for call in (*responses.calls, *chat.calls)) == (
        primary,
        _ranked_session_ips(fresh)[1],
        primary,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("asynchronous", "cross_mode"),
    ((False, False), (False, True), (True, False)),
    ids=("sync", "sync-aclose", "async"),
)
async def test_text_completion_stream_counts_until_closed(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, cross_mode: bool
) -> None:
    from litellm.litellm_core_utils.add_retry_fallback_headers import HiddenParamsAsyncIteratorWrapper
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    session: Final = "text-stream"
    primary: Final = _ranked_session_ips(session)[0]
    fresh, released = tuple(s for i in range(50) if _ranked_session_ips(s := f"text-{i}")[0] == primary)[:2]
    pattern: Final = re.compile(r"http://10\.0\.0\.[123]:8000/v1/(?:chat/)?completions")

    def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    async def async_dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return dns()

    def respond(request: httpx.Request) -> httpx.Response:
        if _request_body(request.content).get("stream") is not True:
            return httpx.Response(200, json=_CHAT_RESPONSE)
        chunk: Final = {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 1,
            "model": "my-model",
            "choices": [{"index": 0, "text": "part", "finish_reason": None}],
        }
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n", headers={"Content-Type": "text/event-stream"})

    monkeypatch.setattr(socket, "getaddrinfo", dns)
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", async_dns)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    router: Final = Router(model_list=[_deployment()], num_retries=0)
    with respx.mock(assert_all_called=True) as transport:
        route: Final = transport.post(url__regex=pattern).mock(side_effect=respond)
        if asynchronous:
            stream: Final = await router.atext_completion(
                model="gpu-model", prompt="hello", stream=True, metadata={"session_id": session}
            )
            assert isinstance(stream, HiddenParamsAsyncIteratorWrapper)
            try:
                assert isinstance(await anext(stream), litellm.TextCompletionResponse)
                await _router_acompletion(router, metadata={"session_id": fresh})
            finally:
                await stream.aclose()
            await _router_acompletion(router, metadata={"session_id": released})
        else:
            sync_stream: Final = router.text_completion(
                model="gpu-model",
                prompt="hello",
                stream=True,
                custom_llm_provider="openai",
                metadata={"session_id": session},
            )
            assert isinstance(sync_stream, TextCompletionStreamWrapper)
            try:
                assert next(sync_stream).choices[0].text == "part"
                _router_completion(router, metadata={"session_id": fresh})
            finally:
                if cross_mode:
                    await sync_stream.aclose()
                else:
                    sync_stream.close()
            _router_completion(router, metadata={"session_id": released})
    assert tuple(call.request.url.host for call in route.calls) == (primary, _ranked_session_ips(fresh)[1], primary)


class _RedisWithoutScripts:
    def info(self) -> Mapping[str, str]:
        return {"redis_version": "7.0"}


class _RedisWithBrokenScripts:
    def __init__(self, result: object) -> None:
        self._result: Final = result

    def info(self) -> Mapping[str, str]:
        return _RedisWithoutScripts().info()

    def eval(self, script: str, numkeys: int, *args: str | int) -> object:
        if isinstance(self._result, RedisConnectionError):
            raise self._result
        return self._result


@pytest.mark.parametrize(
    ("client", "reason"),
    (
        (_RedisWithBrokenScripts(RedisConnectionError("unavailable")), "ConnectionError"),
        (_RedisWithoutScripts(), "Redis client does not support scripts"),
        (_RedisWithBrokenScripts(True), "Invalid Kubernetes pod reservation result"),
        (_RedisWithBrokenScripts(9), "Invalid Kubernetes pod reservation result"),
    ),
)
def test_redis_reservation_error_still_serves_via_discovery(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    client: _RedisWithoutScripts | _RedisWithBrokenScripts,
    reason: str,
) -> None:
    def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    monkeypatch.setattr(socket, "getaddrinfo", dns)
    monkeypatch.setattr(_redis, "get_redis_client", lambda **kwargs: client)
    _clear_proxy_environment(monkeypatch)
    router: Final = Router(model_list=[_deployment()], num_retries=0)
    monkeypatch.setattr(router.cache, "redis_cache", RedisCache(host="unused"))
    with respx.mock(assert_all_called=True) as transport:
        route: Final = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).respond(200, json=_CHAT_RESPONSE)
        _router_completion(router, metadata={"session_id": "fail-open"})
    assert tuple(call.request.url.host for call in route.calls) == (_ranked_session_ips("fail-open")[0],)
    assert tuple(
        record.getMessage().rsplit(": ", 1)[-1]
        for record in caplog.records
        if "Kubernetes pod reservation failed" in record.getMessage()
    ) == (reason,)


def test_open_redis_breaker_skips_both_sync_pod_scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_script: Final = Mock(side_effect=(0, RedisConnectionError("unavailable")))
    client: Final = _RedisWithBrokenScripts(0)
    monkeypatch.setattr(client, "eval", eval_script)
    monkeypatch.setattr(_redis, "get_redis_client", lambda **kwargs: client)
    monkeypatch.setattr(
        redis_cache,
        "breaker_settings",
        lambda: RedisBreakerSettings(failure_threshold=1, recovery_timeout=60.0, timeout_min_duration=5.0),
    )
    cache: Final = RedisCache(host="pod-script-breaker.invalid")
    store: Final = RouterPodSessionStore()
    pods: Final = ("10.0.0.1",)
    reserved: Final = store.reserve("pool", "session", pods, 0, "first", cache)
    assert isinstance(reserved, PodReservation)
    assert store.reserve("pool", "session", pods, 0, "second", cache) == PodReservationFailure("ConnectionError")
    assert store.reserve("pool", "session", pods, 0, "third", cache) == PodReservationFailure(
        "RedisCircuitBreakerOpenError"
    )
    assert store.release(reserved) == PodReservationFailure("RedisCircuitBreakerOpenError")
    assert eval_script.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("failure", "cancel", "stream"))
async def test_router_releases_pod_reservation_when_attempt_ends(monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    started: Final = asyncio.Event()
    never_finishes: Final = asyncio.Event()
    hosts: Final[list[str]] = []  # mutable-ok: capture requests whose response callback can be cancelled

    async def dns(*args: object, **kwargs: object) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3")

    async def respond(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        body: Final = json.loads(request.content)
        if body["messages"][0]["content"] != "first":
            return httpx.Response(200, json=_CHAT_RESPONSE)
        started.set()
        if end == "cancel":
            await never_finishes.wait()
        if end == "failure":
            return httpx.Response(400, json={"error": {"message": "rejected"}})
        chunk: Final = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "my-model",
            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
        }
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n", headers={"Content-Type": "text/event-stream"})

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_proxy_environment(monkeypatch)
    session: Final = "attempt-end"
    primary: Final = _ranked_session_ips(session)[0]
    fresh: Final = next(f"next-{i}" for i in range(50) if _ranked_session_ips(f"next-{i}")[0] == primary)
    with respx.mock(assert_all_called=True) as transport:
        _ = transport.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=respond)
        router: Final = Router(model_list=[_deployment()], num_retries=0)
        pending: Final = asyncio.create_task(
            router.acompletion(
                model="gpu-model",
                messages=[{"role": "user", "content": "first"}],
                metadata={"session_id": session},
                stream=end == "stream",
            )
        )
        await asyncio.wait_for(started.wait(), 5)
        if end == "cancel":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        elif end == "failure":
            with pytest.raises(litellm.BadRequestError, match="rejected"):
                await pending
        else:
            stream: Final = await pending
            await stream.aclose()
        await _router_acompletion(router, metadata={"session_id": fresh})
    assert tuple(hosts) == (primary, primary)


@pytest.mark.asyncio
async def test_router_session_mapping_repeats_across_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    lookups: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    session_ids: Final = tuple(f"session-{index}" for index in range(30))
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()])
        client: Final = _cache_async_client(router)
        for session_id in session_ids:
            await _router_acompletion(router, metadata={"session_id": session_id})
        await _router_acompletion(router)
        for session_id in session_ids:
            await _router_acompletion(router, metadata={"session_id": session_id})
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await client.close()

    first_pass: Final = hosts[: len(session_ids)]
    second_pass: Final = hosts[len(session_ids) + 1 :]
    assert len(set(first_pass)) > 1
    assert hosts[len(session_ids)] == "10.0.0.1"
    assert second_pass == first_pass
    assert next(lookups) == 1


@pytest.mark.asyncio
async def test_generated_session_id_uses_round_robin_pod_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()])
        client: Final = _cache_async_client(router)
        for _ in range(6):
            await _router_acompletion(
                router,
                metadata={
                    "session_id": "generated-session",
                    SESSION_ID_GENERATED_METADATA_KEY: True,
                },
            )
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await client.close()

    assert hosts == ("10.0.0.1", "10.0.0.2", "10.0.0.3") * 2


@pytest.mark.asyncio
async def test_empty_session_id_uses_round_robin_pod_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()])
        client: Final = _cache_async_client(router)
        for _ in range(6):
            await _router_acompletion(router, metadata={"session_id": ""})
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await client.close()

    assert hosts == ("10.0.0.1", "10.0.0.2", "10.0.0.3") * 2


@pytest.mark.asyncio
async def test_session_requests_do_not_advance_round_robin_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()])
        client: Final = _cache_async_client(router)
        await _router_acompletion(router)
        await _router_acompletion(router, metadata={"session_id": "s1"})
        await _router_acompletion(router, metadata={"session_id": "s1"})
        await _router_acompletion(router)
        await _router_acompletion(router, metadata={"session_id": "s1"})
        await _router_acompletion(router)
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await client.close()

    assert tuple(hosts[index] for index in (0, 3, 5)) == (
        "10.0.0.1",
        "10.0.0.2",
        "10.0.0.3",
    )


def test_session_pod_membership_change_remaps_only_affected_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookups: Final = count()
    now: Final = [0.0]

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        lookup_number: Final = next(lookups)
        ips: Final = ("10.0.0.1", "10.0.0.2", "10.0.0.3") if lookup_number == 0 else ("10.0.0.2", "10.0.0.3")
        return _records(*ips, port=int(port or 0))

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    discovery: Final = KubernetesPodDiscovery(
        refresh_interval_seconds=10,
        clock=lambda: now[0],
        proxy_environment=_empty_proxy_environment,
    )

    def host_for(session_id: str) -> str | None:
        return httpx.URL(
            _api_base(discovery.resolve_deployment(_deployment(), {"metadata": {"session_id": session_id}}))
        ).host

    session_ids: Final = tuple(f"session-{index}" for index in range(60))
    initial_hosts: Final = {session_id: host_for(session_id) for session_id in session_ids}
    removed_session_ids: Final = tuple(
        session_id for session_id in session_ids if initial_hosts[session_id] == "10.0.0.1"
    )
    surviving_session_ids: Final = tuple(
        session_id for session_id in session_ids if initial_hosts[session_id] in ("10.0.0.2", "10.0.0.3")
    )
    assert removed_session_ids
    assert surviving_session_ids

    now[0] = 10.0
    remapped_hosts: Final = {session_id: host_for(session_id) for session_id in session_ids}

    assert all(remapped_hosts[session_id] == initial_hosts[session_id] for session_id in surviving_session_ids)
    assert all(remapped_hosts[session_id] in ("10.0.0.2", "10.0.0.3") for session_id in removed_session_ids)
    assert next(lookups) == 2


@pytest.mark.asyncio
async def test_custom_routing_strategy_keeps_sync_and_async_sessions_on_one_pod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    async_lookups: Final = count()
    sync_lookups: Final = count()

    async def async_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(async_lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    def sync_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(sync_lookups)
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", async_getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", sync_getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        async_router: Final = Router(model_list=[_deployment()])
        sync_router: Final = Router(model_list=[_deployment()])
        async_router.set_custom_routing_strategy(_ModelListRoutingStrategy(async_router))
        sync_router.set_custom_routing_strategy(_ModelListRoutingStrategy(sync_router))
        async_client: Final = _cache_async_client(async_router)
        sync_client: Final = _cache_sync_client(sync_router)
        for _ in range(6):
            await _router_acompletion(async_router, metadata={"session_id": "custom-session"})
        for _ in range(6):
            _router_completion(sync_router, metadata={"session_id": "custom-session"})
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await async_client.close()
        sync_client.close()

    assert len(set(hosts[:6])) == 1
    assert len(set(hosts[6:])) == 1
    assert next(async_lookups) == 1
    assert next(sync_lookups) == 1


@pytest.mark.asyncio
async def test_top_level_litellm_session_id_keeps_requests_on_one_pod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()])
        client: Final = _cache_async_client(router)
        for _ in range(6):
            await _router_acompletion(router, litellm_session_id="s1")
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await client.close()

    assert len(set(hosts)) == 1


def test_caller_session_beside_trace_header_keeps_the_pod_across_trace_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    caller_session_id: Final = "chat-session-a"
    caller_pod: Final = _ranked_session_ips(caller_session_id)[0]
    trace_ids: Final = tuple(
        trace_id
        for trace_id in (f"trace-{turn}" for turn in range(20))
        if _ranked_session_ips(trace_id)[0] != caller_pod
    )[:3]
    assert len(trace_ids) == 3

    pods: Final = tuple(
        httpx.URL(
            _api_base(
                discovery.resolve_deployment(
                    _deployment(),
                    {
                        "litellm_session_id": trace_id,
                        "metadata": {CALLER_SESSION_ID_METADATA_KEY: caller_session_id},
                    },
                )
            )
        ).host
        for trace_id in trace_ids
    )

    assert pods == (caller_pod, caller_pod, caller_pod)


def test_proxy_headers_with_trace_and_session_id_pin_the_pod_without_log_correlation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    caller_session_id: Final = "chat-session-a"
    caller_pod: Final = _ranked_session_ips(caller_session_id)[0]
    trace_ids: Final = tuple(
        trace_id
        for trace_id in (f"trace-{turn}" for turn in range(20))
        if _ranked_session_ips(trace_id)[0] != caller_pod
    )[:3]
    assert len(trace_ids) == 3

    def resolve_turn(trace_id: str) -> str:
        data: Final = LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
            {"x-litellm-trace-id": trace_id, "x-litellm-session-id": caller_session_id},
            {"model": "gpu-model", "metadata": {}},
            "metadata",
        )
        return httpx.URL(_api_base(discovery.resolve_deployment(_deployment(), data))).host

    assert tuple(resolve_turn(trace_id) for trace_id in trace_ids) == (caller_pod, caller_pod, caller_pod)


def test_top_level_litellm_session_id_precedes_metadata_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    top_level_session_id: Final = "s1"
    metadata_session_id: Final = "metadata-session"
    top_level_kwargs: Final = {"litellm_session_id": top_level_session_id}
    metadata_kwargs: Final = {"metadata": {"session_id": metadata_session_id}}
    combined_kwargs: Final = {
        "litellm_session_id": top_level_session_id,
        "metadata": {"session_id": metadata_session_id},
    }

    assert _ranked_session_ips(top_level_session_id)[0] != _ranked_session_ips(metadata_session_id)[0]

    top_level_pod: Final = httpx.URL(_api_base(discovery.resolve_deployment(_deployment(), top_level_kwargs))).host
    metadata_pod: Final = httpx.URL(_api_base(discovery.resolve_deployment(_deployment(), metadata_kwargs))).host
    combined_pod: Final = httpx.URL(_api_base(discovery.resolve_deployment(_deployment(), combined_kwargs))).host

    assert top_level_pod != metadata_pod
    assert combined_pod == top_level_pod


@pytest.mark.asyncio
async def test_generated_metadata_ignores_top_level_litellm_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()])
        client: Final = _cache_async_client(router)
        for _ in range(6):
            await _router_acompletion(
                router,
                litellm_session_id="s1",
                metadata={
                    "session_id": "s1",
                    SESSION_ID_GENERATED_METADATA_KEY: True,
                },
            )
        hosts: Final = tuple(call.request.url.host for call in route.calls)
        await client.close()

    assert hosts == ("10.0.0.1", "10.0.0.2", "10.0.0.3") * 2


@pytest.mark.asyncio
async def test_custom_routing_strategy_resolves_pod_hosts_for_sync_and_async_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    async_lookups: Final = count()
    sync_lookups: Final = count()

    async def async_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(async_lookups)
        return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))

    def sync_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        next(sync_lookups)
        return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", async_getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", sync_getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(
            url__regex=re.compile(
                r"http://(?:10\.0\.0\.1|10\.0\.0\.2|vllm-headless\.ns\.svc\.cluster\.local):8000/v1/chat/completions"
            )
        ).mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        _clear_proxy_environment(monkeypatch)
        async_router: Final = Router(model_list=[_deployment()])
        sync_router: Final = Router(model_list=[_deployment()])
        async_router.set_custom_routing_strategy(_ModelListRoutingStrategy(async_router))
        sync_router.set_custom_routing_strategy(_ModelListRoutingStrategy(sync_router))
        for _ in range(4):
            await async_router.acompletion(model="gpu-model", messages=[{"role": "user", "content": "hello"}])
        for _ in range(4):
            sync_router.completion(model="gpu-model", messages=[{"role": "user", "content": "hello"}])
        hosts: Final = tuple(call.request.url.host for call in route.calls)

    assert hosts == ("10.0.0.1", "10.0.0.2") * 4
    assert next(async_lookups) == 1
    assert next(sync_lookups) == 1


@pytest.mark.asyncio
async def test_router_async_retry_uses_next_discovered_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    loop: Final = asyncio.get_running_loop()
    attempts: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))

    def response_for(request: httpx.Request) -> httpx.Response:
        attempt: Final = next(attempts)
        status_code: Final = 500 if attempt == 0 else 200
        body: Final = {"error": {"message": "retryable", "type": "server_error"}} if attempt == 0 else _CHAT_RESPONSE
        return httpx.Response(status_code, json=body, request=request)

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(
            url__regex=re.compile(r"http://(?:10\.0\.0\.1|10\.0\.0\.2):8000/v1/chat/completions")
        ).mock(side_effect=response_for)
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()], num_retries=1)

        response: Final = await router.acompletion(
            model="gpu-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        hosts: Final = tuple(call.request.url.host for call in route.calls)

    assert response.choices[0].message.content == "ok"
    assert hosts == ("10.0.0.1", "10.0.0.2")


async def _session_calls_while_its_pod_fails(
    monkeypatch: pytest.MonkeyPatch, session_id: str, calls: int, **request: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The answers ``calls`` overlapping calls of one session get while its pod answers 500, and the pods called."""
    loop: Final = asyncio.get_running_loop()
    pods: Final = ("10.0.0.1", "10.0.0.2")

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records(*pods, port=int(port or 0))

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock() as respx_mock:
        route: Final = respx_mock.post(url__regex=re.compile(r"http://10\.0\.0\.[12]:8000/v1/chat/completions"))
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()], num_retries=1, retry_after=0)

        async def call() -> str:
            response: Final = await router.acompletion(
                model="gpu-model",
                messages=[{"role": "user", "content": "hello"}],
                metadata={"session_id": session_id},
                **request,
            )
            return str(response.choices[0].message.content)

        route.mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        _ = await call()
        session_pod: Final = route.calls.last.request.url.host

        def response_for(sent: httpx.Request) -> httpx.Response:
            if sent.url.host == session_pod:
                return httpx.Response(500, json={"error": {"message": "retryable", "type": "server_error"}})
            return httpx.Response(200, json=_CHAT_RESPONSE)

        route.mock(side_effect=response_for)
        earlier_calls: Final = route.call_count
        answers: Final = await asyncio.gather(*(call() for _ in range(calls)), return_exceptions=True)
        return (
            tuple(str(answer) for answer in answers),
            tuple(
                "session pod" if sent.request.url.host == session_pod else "healthy pod"
                for sent in tuple(route.calls)[earlier_calls:]
            ),
        )


@pytest.mark.asyncio
async def test_session_sending_its_own_api_key_retries_on_the_healthy_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    answers, called = await _session_calls_while_its_pod_fails(monkeypatch, "chat-session", 1, api_key="caller-key")

    assert answers == ("ok",)
    assert called == ("session pod", "healthy pod")


@pytest.mark.asyncio
async def test_overlapping_session_calls_all_retry_on_the_healthy_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    answers, called = await _session_calls_while_its_pod_fails(monkeypatch, "chat-session", 3)

    assert answers == ("ok", "ok", "ok")
    assert sorted(called) == ["healthy pod"] * 3 + ["session pod"] * 3


def test_router_sync_retry_uses_next_discovered_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: Final = count()

    def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", port=int(port or 0))

    def response_for(request: httpx.Request) -> httpx.Response:
        attempt: Final = next(attempts)
        status_code: Final = 500 if attempt == 0 else 200
        body: Final = {"error": {"message": "retryable", "type": "server_error"}} if attempt == 0 else _CHAT_RESPONSE
        return httpx.Response(status_code, json=body, request=request)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(
            url__regex=re.compile(r"http://(?:10\.0\.0\.1|10\.0\.0\.2):8000/v1/chat/completions")
        ).mock(side_effect=response_for)
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()], num_retries=1)

        response: Final = router.completion(
            model="gpu-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        hosts: Final = tuple(call.request.url.host for call in route.calls)

    assert response.choices[0].message.content == "ok"
    assert hosts == ("10.0.0.1", "10.0.0.2")


@pytest.mark.parametrize(
    ("litellm_retry_count", "metadata_retry_count", "expected_rank"),
    [
        (0, None, 0),
        (None, None, 0),
        (True, None, 0),
        ("1", None, 0),
        (-1, None, 0),
        (1, None, 1),
        (True, 1, 1),
        (1, 0, 1),
    ],
)
def test_session_retry_count_selects_ranked_pod(
    monkeypatch: pytest.MonkeyPatch,
    litellm_retry_count: object,
    metadata_retry_count: object,
    expected_rank: int,
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    request_kwargs: Final = {
        "litellm_metadata": {
            "session_id": "s1",
            **({"request_retry_count": litellm_retry_count} if litellm_retry_count is not None else {}),
        },
        "metadata": ({"request_retry_count": metadata_retry_count} if metadata_retry_count is not None else {}),
    }

    resolved: Final = discovery.resolve_deployment(_deployment(), request_kwargs)

    assert httpx.URL(_api_base(resolved)).host == _ranked_session_ips("s1")[expected_rank]


@pytest.mark.asyncio
async def test_router_session_retry_uses_next_rendezvous_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    loop: Final = asyncio.get_running_loop()
    attempts: Final = count()

    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    def response_for(request: httpx.Request) -> httpx.Response:
        attempt: Final = next(attempts)
        status_code: Final = 500 if attempt == 0 else 200
        body: Final = {"error": {"message": "retryable", "type": "server_error"}} if attempt == 0 else _CHAT_RESPONSE
        return httpx.Response(status_code, json=body, request=request)

    monkeypatch.setattr(loop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    session_id: Final = "retry-session"
    with respx.mock(assert_all_called=True) as respx_mock:
        route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=response_for)
        _clear_proxy_environment(monkeypatch)
        router: Final = Router(model_list=[_deployment()], num_retries=1)

        response: Final = await router.acompletion(
            model="gpu-model",
            messages=[{"role": "user", "content": "hello"}],
            metadata={"session_id": session_id},
        )
        hosts: Final = tuple(call.request.url.host for call in route.calls)

    assert response.choices[0].message.content == "ok"
    assert hosts == _ranked_session_ips(session_id)[:2]


@pytest.mark.asyncio
async def test_positional_request_kwargs_reach_all_pod_resolver_decorators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()

    async def async_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    def sync_getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    class _BoundSelector:
        def sync(self, deployment: dict[str, object], request_kwargs: Mapping[str, object]) -> dict[str, object]:
            return deployment

        async def async_call(
            self,
            deployment: dict[str, object],
            request_kwargs: Mapping[str, object],
        ) -> dict[str, object]:
            return deployment

    monkeypatch.setattr(loop, "getaddrinfo", async_getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", sync_getaddrinfo)
    session_id: Final = next(
        candidate
        for candidate in (f"positional-{index}" for index in range(100))
        if _ranked_session_ips(candidate)[0] != "10.0.0.1"
    )
    request_kwargs: Final = {"metadata": {"session_id": session_id}}
    bound_selector: Final = _BoundSelector()
    bound_sync: Final = resolve_pods_after_bound(
        bound_selector.sync,
        KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment),
    )
    bound_async: Final = async_resolve_pods_after_bound(
        bound_selector.async_call,
        KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment),
    )

    bound_sync_result: Final = bound_sync(_deployment(), request_kwargs)
    bound_async_result: Final = await bound_async(_deployment(), request_kwargs)

    assert (
        tuple(httpx.URL(_api_base(result)).host for result in (bound_sync_result, bound_async_result))
        == (_ranked_session_ips(session_id)[0],) * 2
    )


def test_direct_session_id_keyword_does_not_enable_session_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)
    request_kwargs: Final = {"session_id": "s1", "messages": [{"role": "user", "content": "hello"}]}

    selected_ips: Final = tuple(
        httpx.URL(_api_base(discovery.resolve_deployment(_deployment(), request_kwargs))).host for _ in range(3)
    )

    assert selected_ips == ("10.0.0.1", "10.0.0.2", "10.0.0.3")


@pytest.mark.parametrize(
    ("request_kwargs", "selection"),
    [
        ({}, "round_robin"),
        ({"metadata": {"session_id": "s1"}}, "session_affinity"),
        ({"metadata": {"session_id": "s1", "request_retry_count": 1}}, "session_affinity_retry"),
    ],
)
def test_resolved_deployment_records_pod_selection(
    monkeypatch: pytest.MonkeyPatch,
    request_kwargs: dict[str, object],
    selection: str,
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    resolved: Final = discovery.resolve_deployment(_deployment(), request_kwargs)
    pod_ip: Final = httpx.URL(_api_base(resolved)).host

    assert resolved[KUBERNETES_POD_ROUTING_KEY] == {
        "service_host": httpx.URL(_SERVICE_URL).host,
        "pod_ip": pod_ip,
        "pod_count": 3,
        "selection": selection,
    }


@pytest.mark.parametrize("fallback", ["https", "no_proxy", "empty_ips", "dns_failure"])
def test_unresolved_deployment_does_not_record_pod_selection(
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
) -> None:
    if fallback == "empty_ips":
        _stub_sync_dns(monkeypatch)
    if fallback == "dns_failure":

        def failing_getaddrinfo(
            host: str | None,
            port: str | int | None,
            family: int = 0,
            type: int = 0,
            proto: int = 0,
            flags: int = 0,
        ) -> list[_AddrInfo]:
            raise socket.gaierror(socket.EAI_AGAIN, "temporary failure")

        monkeypatch.setattr(socket, "getaddrinfo", failing_getaddrinfo)
    if fallback == "no_proxy":
        _stub_sync_dns(monkeypatch, "10.0.0.1")

    proxy_environment: Final = (
        _proxy_environment("vllm-headless.ns.svc.cluster.local") if fallback == "no_proxy" else _empty_proxy_environment
    )
    api_base: Final = "https://vllm-headless.ns.svc.cluster.local:8000/v1" if fallback == "https" else _SERVICE_URL
    discovery: Final = KubernetesPodDiscovery(proxy_environment=proxy_environment)
    deployment: Final = _deployment(api_base=api_base)

    resolved: Final = discovery.resolve_deployment(deployment)

    assert resolved is deployment
    assert KUBERNETES_POD_ROUTING_KEY not in resolved


def test_session_affinity_stays_sticky_when_blake2b_takes_no_digest_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A FIPS Python that routes BLAKE2b through OpenSSL rejects digest_size, as seen on UBI9 Python 3.12."""
    ips: Final = ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    session_ids: Final = tuple(f"session-{index}" for index in range(30))

    def openssl_blake2b(data: bytes = b"", *, usedforsecurity: bool = True, **kwargs: object) -> object:
        if kwargs:
            raise TypeError("openssl_blake2b() takes at most 2 arguments (3 given)")
        raise ValueError("blake2b is blocked when usedforsecurity=True")

    monkeypatch.setattr(hashlib, "blake2b", openssl_blake2b)
    _stub_sync_dns(monkeypatch, *ips)
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    def hosts(session_id: str) -> tuple[str, ...]:
        return tuple(
            httpx.URL(
                _api_base(
                    discovery.resolve_deployment(
                        _deployment(), {"metadata": {"session_id": session_id, "request_retry_count": retry_count}}
                    )
                )
            ).host
            for retry_count in range(len(ips))
        )

    first_pass: Final = {session_id: hosts(session_id) for session_id in session_ids}

    assert first_pass == {session_id: hosts(session_id) for session_id in session_ids}
    assert all(sorted(ranked) == sorted(ips) for ranked in first_pass.values())
    assert {ranked[0] for ranked in first_pass.values()} == set(ips)


_PLAIN_URL: Final = "http://plain-vllm.ns.svc.cluster.local:8000/v1"
_SERVICE_HOST: Final = "vllm-headless.ns.svc.cluster.local"


class _ManualClock:
    def __init__(self) -> None:
        self.seconds: float = 0.0

    def __call__(self) -> float:
        return self.seconds

    def advance(self, seconds: float) -> None:
        self.seconds += seconds


def _stub_async_three_pod_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def getaddrinfo(
        host: str | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[_AddrInfo]:
        return _records("10.0.0.1", "10.0.0.2", "10.0.0.3", port=int(port or 0))

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def _failing_pods(status_code: int, *pod_ips: str) -> Callable[[httpx.Request], httpx.Response]:
    def response_for(request: httpx.Request) -> httpx.Response:
        if request.url.host not in pod_ips:
            return httpx.Response(200, json=_CHAT_RESPONSE, request=request)
        return httpx.Response(status_code, json={"error": {"message": "pod failed", "type": "error"}}, request=request)

    return response_for


def _deployment_with(deployment: Mapping[str, object], deployment_id: str, **params: int) -> dict[str, object]:
    litellm_params: Final = deployment["litellm_params"]
    assert isinstance(litellm_params, Mapping)
    return {**deployment, "litellm_params": {**litellm_params, **params}, "model_info": {"id": deployment_id}}


_POD_COOLDOWN_SECONDS: Final = 600.0


def _pods_and_plain_router() -> Router:
    return Router(
        model_list=[
            _deployment_with(_deployment(), "pods", order=1),
            _deployment_with(_deployment(_PLAIN_URL, kubernetes_pod_discovery=None), "plain", order=2),
        ],
        num_retries=0,
        cooldown_time=_POD_COOLDOWN_SECONDS,
    )


def _mostly_pods_router(model: str = "openai/my-model") -> Router:
    return Router(
        model_list=[
            _deployment_with(_deployment(model=model), "pods", weight=1000),
            _deployment_with(_deployment(_PLAIN_URL, kubernetes_pod_discovery=None, model=model), "plain", weight=1),
        ],
        num_retries=2,
        cooldown_time=_POD_COOLDOWN_SECONDS,
    )


def _pods_beside_a_rarely_picked_plain_deployment(model: str = "openai/my-model") -> list[dict[str, object]]:
    return [
        _deployment_with(_deployment(model=model), "pods", weight=1_000_000),
        _deployment_with(_deployment(_PLAIN_URL, kubernetes_pod_discovery=None, model=model), "plain", weight=1),
    ]


async def _send_chats(router: Router, model: str, requests: int) -> None:
    for _ in range(requests):
        with contextlib.suppress(openai.APIStatusError):
            await router.acompletion(model=model, messages=[{"role": "user", "content": "hello"}])


def _send_chats_sync(router: Router, model: str, requests: int) -> None:
    for _ in range(requests):
        with contextlib.suppress(openai.APIStatusError):
            router.completion(model=model, messages=[{"role": "user", "content": "hello"}])


def _chunk_event(choice: Mapping[str, object]) -> str:
    chunk: Final = {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "my-model"}
    return f"data: {json.dumps({**chunk, 'choices': [choice]})}\n\n"


_FIRST_CHUNK: Final = _chunk_event({"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None})
_STREAM_BODY: Final = (
    f"{_FIRST_CHUNK}{_chunk_event({'index': 0, 'delta': {}, 'finish_reason': 'stop'})}data: [DONE]\n\n"
)
_SSE_HEADERS: Final = {"content-type": "text/event-stream"}


class _StreamBrokenAfterFirstChunk(httpx.AsyncByteStream, httpx.SyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _FIRST_CHUNK.encode()
        raise httpx.ReadError("pod went away")

    def __iter__(self) -> Iterator[bytes]:
        yield _FIRST_CHUNK.encode()
        raise httpx.ReadError("pod went away")


def _stream_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=_STREAM_BODY, headers=_SSE_HEADERS, request=request)


def _failing_stream_pods(*pod_ips: str) -> Callable[[httpx.Request], httpx.Response]:
    def response_for(request: httpx.Request) -> httpx.Response:
        if request.url.host in pod_ips:
            return httpx.Response(429, json={"error": {"message": "pod failed", "type": "error"}}, request=request)
        return _stream_response(request)

    return response_for


async def _read_streams(router: Router, model: str, requests: int) -> None:
    for _ in range(requests):
        with contextlib.suppress(openai.APIError):
            stream = await router.acompletion(model=model, messages=[{"role": "user", "content": "hello"}], stream=True)
            _ = [chunk async for chunk in stream]


def _read_streams_sync(router: Router, model: str, requests: int) -> None:
    for _ in range(requests):
        with contextlib.suppress(openai.APIError):
            _ = list(router.completion(model=model, messages=[{"role": "user", "content": "hello"}], stream=True))


def _hosts(route: respx.Route) -> tuple[str, ...]:
    return tuple(call.request.url.host for call in route.calls)


def _second_pod_failing_and_third_failing_half(stream: bool) -> Callable[[httpx.Request], httpx.Response]:
    third_pod_calls: Final = count()

    def response_for(request: httpx.Request) -> httpx.Response:
        fails: Final = request.url.host == "10.0.0.2" or (
            request.url.host == "10.0.0.3" and next(third_pod_calls) % 2 == 1
        )
        if fails:
            return httpx.Response(500, json={"error": {"message": "pod failed", "type": "error"}}, request=request)
        return _stream_response(request) if stream else httpx.Response(200, json=_CHAT_RESPONSE, request=request)

    return response_for


def _third_pod_failing_three_of_five(stream: bool) -> Callable[[httpx.Request], httpx.Response]:
    third_pod_calls: Final = count()

    def response_for(request: httpx.Request) -> httpx.Response:
        if request.url.host == "10.0.0.3" and next(third_pod_calls) % 2 == 0:
            return httpx.Response(500, json={"error": {"message": "pod failed", "type": "error"}}, request=request)
        return _stream_response(request) if stream else httpx.Response(200, json=_CHAT_RESPONSE, request=request)

    return response_for


_REQUESTS_UNTIL_THE_SECOND_POD_COOLS: Final = DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS * 3 - 1
_REQUESTS_AFTER_IT_COOLS: Final = DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS * 4
_THIRD_POD_REQUESTS: Final = DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS - 1 + _REQUESTS_AFTER_IT_COOLS // 2


def _third_pod_breaks_midway_then_fails() -> Callable[[httpx.Request], httpx.Response]:
    third_pod_calls: Final = count(1)

    def response_for(request: httpx.Request) -> httpx.Response:
        if request.url.host != "10.0.0.3":
            return _stream_response(request)
        if next(third_pod_calls) < DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS:
            return httpx.Response(200, stream=_StreamBrokenAfterFirstChunk(), headers=_SSE_HEADERS, request=request)
        return httpx.Response(500, json={"error": {"message": "pod failed", "type": "error"}}, request=request)

    return response_for


@pytest.mark.asyncio
async def test_pod_429_takes_only_that_pod_out_and_keeps_its_deployment_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()

        await _send_chats(router, "gpu-model", 9)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert _hosts(pod_route) == (
        "10.0.0.1",
        "10.0.0.2",
        "10.0.0.3",
        "10.0.0.1",
        "10.0.0.2",
        "10.0.0.1",
        "10.0.0.2",
        "10.0.0.1",
        "10.0.0.2",
    )
    assert cooled_deployments == []


def test_pod_429_on_a_sync_call_takes_only_that_pod_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        router: Final = _pods_and_plain_router()

        _send_chats_sync(router, "gpu-model", 6)
        cooled_deployments: Final = get_cooldown_deployments(RoutingContext(router), None)

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1")
    assert cooled_deployments == []


@pytest.mark.asyncio
async def test_deployment_cools_down_once_its_last_live_pod_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()

        await _send_chats(router, "gpu-model", 5)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert tuple(sorted(_hosts(pod_route))) == ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    assert cooled_deployments == ["pods"]


@pytest.mark.asyncio
async def test_a_deployment_whose_every_pod_fails_cools_down_after_as_many_failures_as_one_without_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(500, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        plain_route: Final = respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        router: Final = _pods_and_plain_router()
        requests: Final = DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS * 3

        await _send_chats(router, "gpu-model", requests)

    assert (pod_route.call_count, plain_route.call_count) == (DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS, requests)


@pytest.mark.asyncio
async def test_pod_429_in_a_single_deployment_group_takes_that_pod_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=_POD_COOLDOWN_SECONDS)

        await _send_chats(router, "gpu-model", 7)

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2")


def _plain_response(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream"):
        return _stream_response(request)
    return httpx.Response(200, json=_CHAT_RESPONSE, request=request)


async def _answer(router: Router, stream: bool) -> str | None:
    messages: Final = [{"role": "user", "content": "hello"}]
    if not stream:
        response: Final = await router.acompletion(model="gpu-model", messages=messages)
        return response.choices[0].message.content
    chunks: Final = await router.acompletion(model="gpu-model", messages=messages, stream=True)
    return "".join([chunk.choices[0].delta.content or "" async for chunk in chunks])


def _answer_sync(router: Router) -> str | None:
    response: Final = router.completion(model="gpu-model", messages=[{"role": "user", "content": "hello"}])
    return response.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("calls", "streams"))
async def test_requests_retry_on_another_deployment_when_every_pod_rate_limits(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(side_effect=_plain_response)
        router: Final = _mostly_pods_router()

        answers: Final = [await _answer(router, stream) for _ in range(6)]

    assert answers == ["ok"] * 6


def test_sync_calls_retry_on_another_deployment_when_every_pod_rate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(side_effect=_plain_response)
        router: Final = _mostly_pods_router()

        answers: Final = [_answer_sync(router) for _ in range(6)]

    assert answers == ["ok"] * 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "disable_cooldowns", "num_retries"),
    ((429, False, 2), (503, True, 1), (503, False, 1)),
    ids=("pod-cooling", "cooldowns-off", "pod-left-in-rotation"),
)
async def test_healthy_pods_serve_the_retry_after_a_pod_failure_while_the_other_deployment_is_down(
    monkeypatch: pytest.MonkeyPatch, status_code: int, disable_cooldowns: bool, num_retries: int
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(status_code, "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(
            side_effect=_failing_pods(503, httpx.URL(_PLAIN_URL).host)
        )
        router: Final = Router(
            model_list=_pods_beside_a_rarely_picked_plain_deployment(),
            num_retries=num_retries,
            disable_cooldowns=disable_cooldowns,
        )

        answers: Final = [await _answer(router, stream=False) for _ in range(6)]

    assert answers == ["ok"] * 6
    assert "10.0.0.3" in _hosts(pod_route)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (429, 503))
async def test_a_lone_pod_deployment_retries_a_failed_pod_on_another_pod(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(status_code, "10.0.0.3")
        )
        router: Final = Router(model_list=[_deployment()], num_retries=2, cooldown_time=_POD_COOLDOWN_SECONDS)

        answers: Final = [await _answer(router, stream=False) for _ in range(3)]

    assert answers == ["ok"] * 3
    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1")


class _StreamBrokenBeforeContent(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _chunk_event({"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}).encode()
        raise httpx.ReadError("pod went away")


def _third_pod_breaking_streams_before_content(request: httpx.Request) -> httpx.Response:
    if request.url.host == "10.0.0.3":
        return httpx.Response(200, stream=_StreamBrokenBeforeContent(), headers=_SSE_HEADERS, request=request)
    return _stream_response(request)


async def _messages_answer(router: Router) -> tuple[str, str]:
    stream: Final = await router.aanthropic_messages(
        model="gpu-model", max_tokens=8, stream=True, messages=[{"role": "user", "content": "hello"}]
    )
    body: Final = b"".join([chunk async for chunk in stream])
    events: Final = [
        json.loads(line.removeprefix(b"data: ")) for line in body.splitlines() if line.startswith(b"data: ")
    ]
    text: Final = "".join(event["delta"]["text"] for event in events if event["type"] == "content_block_delta")
    return text, events[-1]["type"]


@pytest.mark.asyncio
async def test_messages_streams_rate_limited_on_every_pod_retry_on_another_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(side_effect=_plain_response)
        router: Final = _mostly_pods_router("hosted_vllm/my-model")

        answers: Final = [await _messages_answer(router) for _ in range(3)]

    assert answers == [("ok", "message_stop")] * 3


def _stream_opening_with_a_rate_limit_error(request: httpx.Request) -> httpx.Response:
    error: Final = {"error": {"message": "rate limited", "type": "rate_limit_error", "code": 429}}
    return httpx.Response(200, text=f"data: {json.dumps(error)}\n\n", headers=_SSE_HEADERS, request=request)


@pytest.mark.asyncio
async def test_a_stream_rate_limited_in_its_first_chunk_takes_its_only_retry_on_another_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_stream_opening_with_a_rate_limit_error
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(side_effect=_plain_response)
        router: Final = Router(
            model_list=_pods_beside_a_rarely_picked_plain_deployment(),
            num_retries=1,
            cooldown_time=_POD_COOLDOWN_SECONDS,
        )

        answer: Final = await _answer(router, stream=True)

    assert answer == "ok"
    assert _hosts(pod_route) == ("10.0.0.1",)


@pytest.mark.asyncio
async def test_a_stream_broken_before_content_retries_on_a_healthy_pod_while_the_other_deployment_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_third_pod_breaking_streams_before_content
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(
            side_effect=_failing_pods(503, httpx.URL(_PLAIN_URL).host)
        )
        router: Final = Router(
            model_list=_pods_beside_a_rarely_picked_plain_deployment("hosted_vllm/my-model"),
            num_retries=1,
            cooldown_time=_POD_COOLDOWN_SECONDS,
        )

        answers: Final = [await _messages_answer(router) for _ in range(6)]

    assert answers == [("ok", "message_stop")] * 6
    assert "10.0.0.3" in _hosts(pod_route)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("calls", "streams"))
async def test_pod_failing_its_calls_is_taken_out_and_one_failing_half_stays(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_second_pod_failing_and_third_failing_half(stream)
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=600)

        await (_read_streams if stream else _send_chats)(
            router, "gpu-model", _REQUESTS_UNTIL_THE_SECOND_POD_COOLS + _REQUESTS_AFTER_IT_COOLS
        )
        hosts: Final = _hosts(pod_route)

    assert hosts.count("10.0.0.2") == DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS
    assert hosts.count("10.0.0.3") == _THIRD_POD_REQUESTS


def _realtime_session_logging(session: int) -> Logging:
    return Logging(
        model="my-model",
        messages=[],
        stream=False,
        call_type="_arealtime",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=f"realtime-session-{session}",
        function_id="realtime-session",
    )


@pytest.mark.asyncio
async def test_pod_refusing_half_its_realtime_sessions_stays_in_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    hosts: Final[list[str]] = []
    third_pod_sessions: Final = count()

    async def session_on_a_pod(**kwargs: object) -> None:
        host: Final = httpx.URL(str(kwargs["api_base"])).host
        hosts.append(host)
        session_logging: Final = kwargs["litellm_logging_obj"]
        assert isinstance(session_logging, Logging)
        if host == "10.0.0.3" and next(third_pod_sessions) % 2 == 1:
            refusal: Final = litellm.InternalServerError(message="pod failed", llm_provider="openai", model="my-model")
            session_logging.model_call_details.update(
                {REALTIME_SESSION_FAILURE_LOGGED_KEY: True, REALTIME_SESSION_REFUSAL_KEY: refusal}
            )
        else:
            session_logging.model_call_details[REALTIME_SESSION_SUCCESS_LOGGED_KEY] = True

    monkeypatch.setattr(litellm, "_arealtime", session_on_a_pod)
    router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=600)

    for session in range(60):
        await router._arealtime(model="gpu-model", litellm_logging_obj=_realtime_session_logging(session))

    assert collections.Counter(hosts) == {"10.0.0.1": 20, "10.0.0.2": 20, "10.0.0.3": 20}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("calls", "streams"))
async def test_pod_failing_three_of_its_first_five_calls_is_taken_out_at_its_fifth(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_third_pod_failing_three_of_five(stream)
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=600)

        await (_read_streams if stream else _send_chats)(router, "gpu-model", DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS * 6)
        hosts: Final = _hosts(pod_route)

    assert hosts.count("10.0.0.3") == DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS


@pytest.mark.parametrize("stream", (False, True), ids=("calls", "streams"))
def test_pod_failing_its_sync_calls_is_taken_out_and_one_failing_half_stays(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_second_pod_failing_and_third_failing_half(stream)
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=600)

        (_read_streams_sync if stream else _send_chats_sync)(
            router, "gpu-model", _REQUESTS_UNTIL_THE_SECOND_POD_COOLS + _REQUESTS_AFTER_IT_COOLS
        )
        hosts: Final = _hosts(pod_route)

    assert hosts.count("10.0.0.2") == DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS
    assert hosts.count("10.0.0.3") == _THIRD_POD_REQUESTS


def test_sync_streams_breaking_midway_count_toward_the_pods_failure_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    _clear_proxy_environment(monkeypatch)
    requests_until_threshold: Final = DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS * 3
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_third_pod_breaks_midway_then_fails()
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=_POD_COOLDOWN_SECONDS)

        _read_streams_sync(router, "gpu-model", requests_until_threshold + 4)
        hosts: Final = _hosts(pod_route)

    assert hosts.count("10.0.0.3") == DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS
    assert hosts[requests_until_threshold:] == ("10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2")


@pytest.mark.asyncio
async def test_streams_breaking_midway_count_toward_the_pods_failure_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    requests_until_threshold: Final = DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS * 3
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_third_pod_breaks_midway_then_fails()
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=_POD_COOLDOWN_SECONDS)

        await _read_streams(router, "gpu-model", requests_until_threshold + 4)
        hosts: Final = _hosts(pod_route)

    assert hosts.count("10.0.0.3") == DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS
    assert hosts[requests_until_threshold:] == ("10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2")


@pytest.mark.asyncio
async def test_pod_429_on_a_stream_takes_only_that_pod_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_stream_pods("10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(side_effect=_failing_stream_pods())
        router: Final = _pods_and_plain_router()

        await _read_streams(router, "gpu-model", 6)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1")
    assert cooled_deployments == []


@pytest.mark.asyncio
async def test_fallback_pod_429_takes_only_that_pod_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "primary failed", "type": "error"}})
        )
        primary: Final = {
            "model_name": "primary-model",
            "litellm_params": {"model": "openai/primary", "api_base": _PLAIN_URL, "api_key": "fake"},
            "model_info": {"id": "primary"},
        }
        router: Final = Router(
            model_list=[primary, _deployment()],
            fallbacks=[{"primary-model": ["gpu-model"]}],
            num_retries=0,
            cooldown_time=_POD_COOLDOWN_SECONDS,
        )

        await _send_chats(router, "primary-model", 6)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1")
    assert "registered-id" not in cooled_deployments


def _blocked_hop_logging(pod_api_base: str) -> Logging:
    logging_obj: Final = Logging(
        model="my-model",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="blocked-hop",
        function_id="blocked-hop",
    )
    logging_obj.update_environment_variables(
        model="my-model", user=None, optional_params={}, litellm_params={"api_base": pod_api_base}
    )
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = datetime(2026, 1, 1)
    logging_obj.mark_logging_complete("async_failure")
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = datetime(2026, 1, 2)
    return logging_obj


def _pod_rate_limit(deployment_id: str) -> litellm.RateLimitError:
    error: Final = litellm.RateLimitError(message="pod failed", llm_provider="openai", model="my-model")
    setattr(error, "failed_deployment_id", deployment_id)
    return error


@pytest.mark.asyncio
async def test_blocked_fallback_hop_pod_429_takes_only_that_pod_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        router: Final = _pods_and_plain_router()
        await _send_chats(router, "gpu-model", 1)

        router.trigger_fallback_cooldown(
            {"litellm_logging_obj": _blocked_hop_logging("http://10.0.0.2:8000/v1")},
            _pod_rate_limit("pods"),
            False,
        )
        await _send_chats(router, "gpu-model", 4)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.3", "10.0.0.1", "10.0.0.3", "10.0.0.1")
    assert cooled_deployments == []


@pytest.mark.asyncio
async def test_logged_pod_429_takes_only_that_pod_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            return_value=httpx.Response(200, json=_CHAT_RESPONSE)
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()
        await _send_chats(router, "gpu-model", 1)

        cooled_the_deployment: Final = router.deployment_callback_on_failure(
            kwargs={
                "exception": _pod_rate_limit("pods"),
                "litellm_params": {"api_base": "http://10.0.0.2:8000/v1", "model_info": {"id": "pods"}},
            },
            completion_response=None,
            start_time=0,
            end_time=1,
        )
        await _send_chats(router, "gpu-model", 4)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert cooled_the_deployment is False
    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.3", "10.0.0.1", "10.0.0.3", "10.0.0.1")
    assert cooled_deployments == []


def _pod_id(ip: str, deployment_id: str = "registered-id") -> str:
    return KubernetesPod(deployment_id=deployment_id, service_host=_SERVICE_HOST, port=8000, ip=ip).counter_id


def _shared_cooldowns() -> RouterCooldownStore:
    return RouterCooldownStore(connect(None).router_cooldowns())


def _cool_pods(cooldowns: RouterCooldownStore, *ips: str, started: float, deployment_id: str = "registered-id") -> None:
    for ip in ips:
        cooldowns.put(
            _pod_id(ip, deployment_id),
            {
                "exception_received": "rate limited",
                "status_code": "429",
                "timestamp": started,
                "cooldown_time": _POD_COOLDOWN_SECONDS,
            },
            _POD_COOLDOWN_SECONDS,
        )


def _pod_routing(resolved: Mapping[str, object]) -> Mapping[str, object]:
    routing: Final = resolved[KUBERNETES_POD_ROUTING_KEY]
    assert isinstance(routing, dict)
    return cast(Mapping[str, object], routing)


def test_a_pod_cooling_in_the_shared_store_moves_only_its_own_sessions_on_every_worker_until_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    cooldowns: Final = _shared_cooldowns()
    workers: Final = tuple(
        KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, cooldowns=cooldowns) for _ in range(2)
    )
    sessions: Final = tuple(f"session-{index}" for index in range(30))

    def session_hosts(worker: KubernetesPodDiscovery) -> tuple[str, ...]:
        return tuple(
            httpx.URL(_api_base(worker.resolve_deployment(_deployment(), {"metadata": {"session_id": session}}))).host
            for session in sessions
        )

    before: Final = session_hosts(workers[0])
    _cool_pods(cooldowns, "10.0.0.3", started=time.time())
    during: Final = tuple(session_hosts(worker) for worker in workers)
    _cool_pods(cooldowns, "10.0.0.3", started=time.time() - 2 * _POD_COOLDOWN_SECONDS)
    after: Final = session_hosts(workers[1])

    assert "10.0.0.3" in before
    assert during[0] == during[1]
    assert "10.0.0.3" not in during[1]
    assert all(
        during_host == before_host for before_host, during_host in zip(before, during[1]) if before_host != "10.0.0.3"
    )
    assert after == before


@pytest.mark.asyncio
async def test_async_round_robin_skips_a_pod_cooling_in_the_shared_store(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    cooldowns: Final = _shared_cooldowns()
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, cooldowns=cooldowns)
    _cool_pods(cooldowns, "10.0.0.2", started=time.time())

    resolved: Final = [await discovery.async_resolve_deployment(_deployment()) for _ in range(4)]

    assert [httpx.URL(_api_base(deployment)).host for deployment in resolved] == [
        "10.0.0.1",
        "10.0.0.3",
        "10.0.0.1",
        "10.0.0.3",
    ]
    assert {_pod_routing(deployment)["pod_count"] for deployment in resolved} == {3}


def test_a_pod_cooling_for_one_deployment_stays_in_rotation_for_another_deployment_on_the_same_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    cooldowns: Final = _shared_cooldowns()
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, cooldowns=cooldowns)
    _cool_pods(cooldowns, "10.0.0.3", started=time.time(), deployment_id="adapter-a")

    def hosts(deployment_id: str) -> tuple[str, ...]:
        deployment: Final = _deployment_with(_deployment(), deployment_id)
        return tuple(httpx.URL(_api_base(discovery.resolve_deployment(deployment))).host for _ in range(3))

    assert "10.0.0.3" not in hosts("adapter-a")
    assert "10.0.0.3" in hosts("adapter-b")


def test_every_pod_cooled_keeps_rotating_over_all_pods(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    cooldowns: Final = _shared_cooldowns()
    discovery: Final = KubernetesPodDiscovery(
        clock=lambda: 0.0, proxy_environment=_empty_proxy_environment, cooldowns=cooldowns
    )
    first_host: Final = httpx.URL(_api_base(discovery.resolve_deployment(_deployment()))).host
    _cool_pods(cooldowns, "10.0.0.1", "10.0.0.2", "10.0.0.3", started=time.time())

    later_hosts: Final = tuple(httpx.URL(_api_base(discovery.resolve_deployment(_deployment()))).host for _ in range(3))

    assert first_host == "10.0.0.1"
    assert later_hosts == ("10.0.0.2", "10.0.0.3", "10.0.0.1")


def test_a_pod_cooling_mid_rotation_hands_its_turn_to_the_pod_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    cooldowns: Final = _shared_cooldowns()
    discovery: Final = KubernetesPodDiscovery(
        clock=lambda: 0.0, proxy_environment=_empty_proxy_environment, cooldowns=cooldowns
    )

    def next_host() -> str:
        return httpx.URL(_api_base(discovery.resolve_deployment(_deployment()))).host

    before: Final = (next_host(), next_host())
    _cool_pods(cooldowns, "10.0.0.2", started=time.time())
    during: Final = tuple(next_host() for _ in range(4))

    assert (before, during) == (("10.0.0.1", "10.0.0.2"), ("10.0.0.3", "10.0.0.1", "10.0.0.3", "10.0.0.1"))


@pytest.mark.asyncio
async def test_a_session_whose_pod_keeps_failing_moves_to_the_pod_its_retry_answered_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    hosts: Final[list[str]] = []  # mutable-ok: records each pod call in order

    def response_for(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == hosts[0]:
            return httpx.Response(500, json={"error": {"message": "pod failed", "type": "error"}}, request=request)
        return httpx.Response(200, json=_CHAT_RESPONSE, request=request)

    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=response_for)
        router: Final = Router(model_list=[_deployment()], num_retries=1, cooldown_time=_POD_COOLDOWN_SECONDS)
        answers: Final = [
            (
                await router.acompletion(
                    model="gpu-model",
                    messages=[{"role": "user", "content": "hello"}],
                    metadata={"session_id": "chat-1"},
                )
            ).id
            for _ in range(4)
        ]

    assert answers == [_CHAT_RESPONSE["id"]] * 4
    assert hosts.count(hosts[0]) == 1
    assert len(set(hosts[1:])) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session",
    ({"metadata": {"session_id": "chat-1"}}, {"litellm_session_id": "chat-1"}),
    ids=("metadata-session", "top-level-session"),
)
async def test_a_session_retried_onto_the_pods_after_another_deployment_fails_stays_on_its_pod(
    monkeypatch: pytest.MonkeyPatch, session: Mapping[str, object]
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=_failing_pods(429))
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(
            side_effect=_failing_pods(429, httpx.URL(_PLAIN_URL).host)
        )
        router: Final = Router(
            model_list=[
                _deployment_with(_deployment(_PLAIN_URL, kubernetes_pod_discovery=None), "plain", order=1),
                _deployment_with(_deployment(), "pods", order=2),
            ],
            num_retries=1,
            disable_cooldowns=True,
        )
        for _ in range(3):
            _ = await router.acompletion(model="gpu-model", messages=[{"role": "user", "content": "hello"}], **session)

    assert len(_hosts(pod_route)) == 3
    assert len(set(_hosts(pod_route))) == 1


@pytest.mark.asyncio
async def test_a_session_whose_pod_fails_in_a_fallback_retries_on_another_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    hosts: Final[list[str]] = []  # mutable-ok: records each pod call in order

    def response_for(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == hosts[0]:
            return httpx.Response(500, json={"error": {"message": "pod failed", "type": "error"}}, request=request)
        return httpx.Response(200, json=_CHAT_RESPONSE, request=request)

    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=response_for)
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "primary failed", "type": "error"}})
        )
        primary: Final = {
            "model_name": "primary-model",
            "litellm_params": {"model": "openai/primary", "api_base": _PLAIN_URL, "api_key": "fake"},
            "model_info": {"id": "primary"},
        }
        router: Final = Router(
            model_list=[primary, _deployment()], fallbacks=[{"primary-model": ["gpu-model"]}], num_retries=1
        )
        response: Final = await router.acompletion(
            model="primary-model", messages=[{"role": "user", "content": "hello"}], metadata={"session_id": "chat-1"}
        )

    assert response.id == _CHAT_RESPONSE["id"]
    assert len(hosts) == 2
    assert hosts[0] != hosts[1]


@pytest.mark.parametrize(
    ("previous_models", "moves"),
    (
        ([{"deployment_id": "registered-id"}, {"deployment_id": "other"}], False),
        ([{"deployment_id": "other"}, {"deployment_id": "registered-id"}], True),
        ("registered-id", False),
    ),
    ids=("another-deployment-failed-last", "its-own-deployment-failed-last", "malformed-failures"),
)
def test_a_session_attempt_moves_off_its_pod_only_when_its_own_deployment_failed_last(
    monkeypatch: pytest.MonkeyPatch, previous_models: object, moves: bool
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

    def attempt(attempt_id: str, retry: Mapping[str, object]) -> object:
        request: Final = {"metadata": {"session_id": "s1", **retry}}
        resolved, reservation = discovery.resolve_attempt(_deployment(), request, attempt_id, None)
        assert reservation is not None
        return _pod_routing(resolved)["pod_ip"]

    pinned: Final = attempt("first", {})
    retried: Final = attempt("retry", {"request_retry_count": 1, "previous_models": previous_models})

    assert (retried != pinned) is moves


def test_a_session_retry_off_its_cooling_pod_lands_where_its_later_requests_go(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    cooldowns: Final = _shared_cooldowns()
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, cooldowns=cooldowns)
    session_pod: Final = _ranked_session_ips("s1")[0]
    _cool_pods(cooldowns, session_pod, started=time.time())

    def routing(retry: int) -> Mapping[str, object]:
        request: Final = {"metadata": {"session_id": "s1", "request_retry_count": retry}}
        return _pod_routing(discovery.resolve_deployment(_deployment(), request))

    retried, later = routing(1), routing(0)

    assert retried["pod_ip"] == later["pod_ip"] != session_pod
    assert retried["pod_count"] == later["pod_count"] == 3


def test_a_session_attempt_retry_off_its_cooling_pod_lands_where_its_later_attempts_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    cooldowns: Final = _shared_cooldowns()
    discovery: Final = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment, cooldowns=cooldowns)

    def attempt(retry: int, attempt_id: str) -> Mapping[str, object]:
        request: Final = {"metadata": {"session_id": "s1", "request_retry_count": retry}}
        resolved, reservation = discovery.resolve_attempt(_deployment(), request, attempt_id, None)
        assert reservation is not None
        return _pod_routing(resolved)

    session_pod: Final = attempt(0, "first")["pod_ip"]
    _cool_pods(cooldowns, str(session_pod), started=time.time())
    retried: Final = attempt(1, "retry")
    later: Final = attempt(0, "later")

    assert retried["pod_ip"] == later["pod_ip"] != session_pod
    assert retried["pod_count"] == later["pod_count"] == 3


def test_pod_scope_names_only_the_siblings_a_request_can_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    discovery: Final = KubernetesPodDiscovery(
        proxy_environment=_proxy_environment(f"{_SERVICE_HOST},10.0.0.1,10.0.0.3")
    )
    _ = discovery.resolve_deployment(_deployment())

    pod: Final = KubernetesPod(deployment_id="registered-id", service_host=_SERVICE_HOST, port=8000, ip="10.0.0.3")

    assert discovery.pod_scope(pod) == {
        "pod": _pod_id("10.0.0.3"),
        "pod_siblings": (_pod_id("10.0.0.1"),),
    }


@pytest.mark.parametrize(
    ("deployment", "call_litellm_params", "expected"),
    [
        (
            _deployment(),
            {"api_base": "http://10.0.0.2:8000/v1"},
            KubernetesPod(deployment_id="registered-id", service_host=_SERVICE_HOST, port=8000, ip="10.0.0.2"),
        ),
        (
            {**_deployment(), "model_info": {}},
            {"api_base": "http://10.0.0.2:8000/v1"},
            None,
        ),
        (_deployment(), {"api_base": _SERVICE_URL}, None),
        (
            _deployment(),
            {"api_base": "http://10.0.0.9:8000/v1"},
            KubernetesPod(deployment_id="registered-id", service_host=_SERVICE_HOST, port=8000, ip="10.0.0.9"),
        ),
        (_deployment(kubernetes_pod_discovery=None), {"api_base": "http://10.0.0.2:8000/v1"}, None),
        (_deployment(), {}, None),
        (_deployment(), {"api_base": "http://10.0.0.2:port/v1"}, None),
        (_deployment(), None, None),
    ],
    ids=(
        "discovered-pod",
        "no-deployment-id",
        "service-url",
        "pod-gone-from-dns",
        "discovery-off",
        "no-api-base",
        "invalid-url",
        "no-params",
    ),
)
def test_pod_for_call_names_only_a_discovered_pod_of_a_discovery_deployment(
    monkeypatch: pytest.MonkeyPatch,
    deployment: dict[str, object],
    call_litellm_params: Mapping[str, object] | None,
    expected: KubernetesPod | None,
) -> None:
    _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2")
    discovery: Final = KubernetesPodDiscovery(
        clock=lambda: 0.0, proxy_environment=_empty_proxy_environment, cooldowns=_shared_cooldowns()
    )
    _ = discovery.resolve_deployment(_deployment())

    assert discovery.pod_for_call(deployment, call_litellm_params) == expected


@pytest.mark.asyncio
async def test_a_429_from_a_pod_that_left_dns_mid_request_keeps_its_deployment_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    clock: Final = _ManualClock()
    discovery: Final = KubernetesPodDiscovery(
        clock=clock, proxy_environment=_empty_proxy_environment, cooldowns=_shared_cooldowns()
    )

    def pod_3_leaves_dns_then_answers_429(request: httpx.Request) -> httpx.Response:
        if request.url.host == "10.0.0.3":
            _stub_sync_dns(monkeypatch, "10.0.0.1", "10.0.0.2")
            clock.advance(discovery.refresh_interval_seconds)
            _ = discovery.resolve_deployment(_deployment_with(_deployment(), "pods"))
        return _failing_pods(429, "10.0.0.3")(request)

    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=pod_3_leaves_dns_then_answers_429
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()
        router.kubernetes_pod_discovery = discovery

        await _send_chats(router, "gpu-model", 5)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    hosts: Final = _hosts(pod_route)
    assert hosts[:3] == ("10.0.0.1", "10.0.0.2", "10.0.0.3")
    assert tuple(sorted(hosts[3:])) == ("10.0.0.1", "10.0.0.2")
    assert cooled_deployments == []


@pytest.mark.asyncio
async def test_a_pod_429_cools_only_that_pod_when_the_assigned_discovery_brings_no_cooldown_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()
        router.kubernetes_pod_discovery = KubernetesPodDiscovery(proxy_environment=_empty_proxy_environment)

        await _send_chats(router, "gpu-model", 6)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.2", "10.0.0.1")
    assert cooled_deployments == []


@pytest.mark.asyncio
async def test_every_pod_of_a_single_deployment_group_rate_limiting_keeps_requests_spread_over_all_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=True) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        router: Final = Router(model_list=[_deployment()], num_retries=0, cooldown_time=_POD_COOLDOWN_SECONDS)

        await _send_chats(router, "gpu-model", 9)
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)

    assert collections.Counter(_hosts(pod_route)) == {"10.0.0.1": 3, "10.0.0.2": 3, "10.0.0.3": 3}
    assert cooled_deployments == []


@pytest.fixture
def _prometheus_logger_in_callbacks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def unregister_all() -> None:
        for collector in tuple(REGISTRY._collector_to_names):
            REGISTRY.unregister(collector)

    unregister_all()
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    yield
    unregister_all()


def _registry_samples() -> Iterator[Sample]:
    for metric in REGISTRY.collect():
        yield from metric.samples


def _deployment_samples(name: str, model_id: str) -> tuple[tuple[str | None, float], ...]:
    return tuple(
        (sample.labels.get("exception_status"), sample.value)
        for sample in _registry_samples()
        if sample.name == name and sample.labels.get("model_id") == model_id
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_prometheus_logger_in_callbacks")
async def test_a_pod_cooldown_counts_under_the_pod_cooldown_metric_and_leaves_the_deployments_metrics_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(side_effect=_failing_pods(429, "10.0.0.3"))
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()

        await _send_chats(router, "gpu-model", 4)

    assert (
        _deployment_samples("litellm_deployment_pod_cooled_down_total", "pods"),
        _deployment_samples("litellm_deployment_cooled_down_total", "pods"),
        any(value == 2.0 for _, value in _deployment_samples("litellm_deployment_state", "pods")),
    ) == ((("429", 1.0),), (), False)


async def _logged() -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    await asyncio.sleep(0)
    await GLOBAL_LOGGING_WORKER.flush()


def _deployment_state_lines(model_id: str) -> dict[tuple[str, str], float]:
    return {
        (sample.labels["litellm_model_name"], sample.labels["api_base"]): sample.value
        for sample in _registry_samples()
        if sample.name == "litellm_deployment_state" and sample.labels.get("model_id") == model_id
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("_prometheus_logger_in_callbacks", "proxy_server_imported")
async def test_a_pod_cooldown_writes_the_deployment_state_only_on_the_request_lines_of_the_pods_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        router: Final = _pods_and_plain_router()

        await _send_chats(router, "gpu-model", 4)
        await _logged()

    assert _hosts(pod_route) == ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1")
    assert _deployment_state_lines("pods") == {
        ("my-model", "http://10.0.0.1:8000/v1"): 0.0,
        ("my-model", "http://10.0.0.2:8000/v1"): 0.0,
        ("my-model", "http://10.0.0.3:8000/v1"): 1.0,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_prometheus_registry", "proxy_server_imported")
async def test_a_deployment_cooled_once_every_pod_failed_holds_its_group_line_until_a_success_after_the_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.prometheus_helpers import deployment_state_series

    clock: Final = _ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.1", "10.0.0.2", "10.0.0.3")
        )
        respx_mock.post(f"{_PLAIN_URL}/chat/completions").mock(return_value=httpx.Response(200, json=_CHAT_RESPONSE))
        router: Final = _pods_and_plain_router()

        await _send_chats(router, "gpu-model", 5)
        await _logged()
        cooled_deployments: Final = await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)
        during_the_cooldown: Final = _deployment_state_lines("pods")
        clock.advance(_POD_COOLDOWN_SECONDS)
        RoutingContext(router).health().cooldowns.cooldown_store.evict_local("pods")
        pod_route.side_effect = _failing_pods(429)
        await _send_chats(router, "gpu-model", 1)
        await _logged()

    group_line: Final = ("gpu-model", "http://vllm-headless.ns.svc.cluster.local:8000/v1")
    assert cooled_deployments == ["pods"]
    assert during_the_cooldown[group_line] == 2.0
    assert _deployment_state_lines("pods")[group_line] == 0.0


class _BrokenCooldownMetrics:
    def increment_deployment_pod_cooled_down(self, **labels: object) -> None:  # kwargs-ok: the metric's labels
        raise RuntimeError("metrics backend down")


@pytest.mark.asyncio
async def test_a_pod_cooldown_metric_that_fails_to_record_still_takes_the_pod_out_and_serves_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_async_three_pod_dns(monkeypatch)
    _clear_proxy_environment(monkeypatch)
    monkeypatch.setattr(cooldown_callbacks, "get_prometheus_logger_from_callbacks", _BrokenCooldownMetrics)
    with respx.mock(assert_all_called=False) as respx_mock:
        pod_route: Final = respx_mock.post(url__regex=_THREE_POD_CHAT_PATTERN).mock(
            side_effect=_failing_pods(429, "10.0.0.3")
        )
        router: Final = Router(model_list=[_deployment()], num_retries=1, cooldown_time=_POD_COOLDOWN_SECONDS)

        answers: Final = [
            (await router.acompletion(model="gpu-model", messages=[{"role": "user", "content": "hello"}])).id
            for _ in range(6)
        ]
        hosts: Final = _hosts(pod_route)

    assert answers == [_CHAT_RESPONSE["id"]] * 6
    assert hosts.count("10.0.0.3") == 1
