import asyncio
import concurrent.futures
import hashlib
import inspect
import ipaddress
import socket
import threading
import time
import urllib.request
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from functools import wraps
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # typeshed lacks proxy_bypass_environment
)

import httpx2 as httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_router_logger
from litellm.caching.redis_batch import Batch
from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    KUBERNETES_POD_DISCOVERY_DNS_TIMEOUT_SECONDS,
    KUBERNETES_POD_DISCOVERY_IDLE_EVICTION_SECONDS,
    KUBERNETES_POD_DISCOVERY_REFRESH_INTERVAL_SECONDS,
    KUBERNETES_POD_ROUTING_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.litellm_core_utils.attempt_settlement import release_in_background
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.url_utils import validated_url_host
from litellm.redis.stores.router_pod_sessions import PodReservation, PodReservationFailure, RouterPodSessionStore
from litellm.router_utils.pre_call_checks.deployment_affinity_check import DeploymentAffinityCheck

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache
    from litellm.redis.stores.router_cooldowns import ActiveCooldowns, RouterCooldowns

_SocketAddress: TypeAlias = tuple[str, int] | tuple[str, int, int, int] | tuple[int, bytes]
_AddressInfo: TypeAlias = tuple[socket.AddressFamily, socket.SocketKind, int, str, _SocketAddress]
_SyncLookup: TypeAlias = Future[list[_AddressInfo]]
_AsyncLookup: TypeAlias = asyncio.Future[list[_AddressInfo]]
_CacheKey: TypeAlias = tuple[str, int | None]
_PodSelectionKind: TypeAlias = Literal["round_robin", "session_affinity", "session_affinity_retry"]
_PodSelection: TypeAlias = tuple[str, int, _PodSelectionKind]
_DeploymentT = TypeVar("_DeploymentT")


class _SessionHash(Protocol):
    def copy(self) -> "_SessionHash": ...

    def update(self, data: bytes, /) -> None: ...

    def digest(self) -> bytes: ...


def _session_hash_prefix(session_id: str) -> _SessionHash:
    seed: Final = f"{session_id}\x00".encode()
    try:
        return hashlib.blake2b(seed, digest_size=8, usedforsecurity=False)
    except (TypeError, ValueError):
        # FIPS builds that route blake2b through OpenSSL accept no digest_size
        return hashlib.sha256(seed, usedforsecurity=False)


@dataclass(frozen=True, slots=True)
class KubernetesPodLookup:
    service_host: str
    port: int | None
    pod_ips: tuple[str, ...]
    error: str | None


class _CallParams(TypedDict, total=False):
    api_base: ReadOnly[object]


_CALL_PARAMS_ADAPTER: Final = TypeAdapter(_CallParams)
_FAILURES_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_NO_METADATA: Final[Mapping[str, object]] = MappingProxyType({})


class PodScope(TypedDict, total=False):
    pod: ReadOnly[str]
    pod_siblings: ReadOnly[tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class KubernetesPod:
    deployment_id: str
    service_host: str
    port: int | None
    ip: str

    @property
    def counter_id(self) -> str:
        return f"kubernetes_pod:{self.deployment_id}:{self.service_host}:{self.port}:{self.ip}"


def _retry_count_from_metadata(metadata: object) -> int | None:
    if not isinstance(metadata, Mapping):
        return None
    metadata_mapping: Final = cast(  # cast-ok: request metadata is a string-keyed mapping
        Mapping[str, object], metadata
    )
    retry_count: Final = metadata_mapping.get("request_retry_count")
    if type(retry_count) is int and retry_count >= 0:
        return retry_count
    return None


def _last_failed_deployment_id(metadata: Mapping[str, object]) -> str | None:
    try:
        failures: Final = _FAILURES_ADAPTER.validate_python(metadata.get("previous_models", ()))
    except ValidationError:
        return None
    last: Final = as_str_mapping(failures[-1]) if failures else None
    deployment_id: Final = None if last is None else last.get("deployment_id")
    return deployment_id if isinstance(deployment_id, str) else None


@dataclass(frozen=True, slots=True)
class _PodSet:
    ips: tuple[str, ...]
    resolved_at: float
    last_used_at: float
    cursor: int = 0


def _lookup_outcome(
    done: _SyncLookup | _AsyncLookup,
) -> Sequence[_AddressInfo] | OSError:
    try:
        return done.result()
    except OSError as error:
        return error
    except BaseException as error:  # noqa: BLE001  # a cancelled or crashed lookup is a failed refresh, never a crash
        return OSError(str(error))


class KubernetesPodDiscovery:
    def __init__(
        self,
        refresh_interval_seconds: float = KUBERNETES_POD_DISCOVERY_REFRESH_INTERVAL_SECONDS,
        idle_eviction_seconds: float = KUBERNETES_POD_DISCOVERY_IDLE_EVICTION_SECONDS,
        proxy_environment: Callable[[], Mapping[str, str]] = urllib.request.getproxies_environment,
        clock: Callable[[], float] = time.monotonic,
        dns_timeout_seconds: float = KUBERNETES_POD_DISCOVERY_DNS_TIMEOUT_SECONDS,
        dns_executor: concurrent.futures.Executor | None = None,
        cooldowns: "RouterCooldowns | None" = None,
    ) -> None:
        self.refresh_interval_seconds = refresh_interval_seconds
        self.idle_eviction_seconds = idle_eviction_seconds
        self.dns_timeout_seconds = dns_timeout_seconds
        self._dns_executor = dns_executor or concurrent.futures.ThreadPoolExecutor(
            thread_name_prefix="litellm-k8s-pod-dns"
        )
        self.proxy_environment = proxy_environment
        self.clock = clock
        self._cooldowns: RouterCooldowns | None = cooldowns
        self._cache: Mapping[_CacheKey, _PodSet] = MappingProxyType({})
        self._refreshing: frozenset[_CacheKey] = frozenset()
        self._timed_out: frozenset[_CacheKey] = frozenset()
        self._https_warning_hosts: frozenset[str] = frozenset()
        self._proxy_warning_hosts: frozenset[str] = frozenset()
        self._lock = threading.Lock()
        self.pod_sessions: Final = RouterPodSessionStore(clock)

    def bind_cooldowns(self, cooldowns: "RouterCooldowns") -> None:
        if self._cooldowns is None:
            self._cooldowns = cooldowns

    def _begin_refresh(self, key: _CacheKey, now: float) -> tuple[_PodSet | None, bool]:
        with self._lock:
            self._cache = MappingProxyType(
                {
                    cache_key: pod_set
                    for cache_key, pod_set in self._cache.items()
                    if cache_key in self._refreshing or now - pod_set.last_used_at <= self.idle_eviction_seconds
                }
            )
            cached: Final = self._cache.get(key)
            refreshing: Final = key in self._refreshing
            if cached is not None and (now - cached.resolved_at < self.refresh_interval_seconds or refreshing):
                return cached, False
            if refreshing:
                return None, False
            self._refreshing = self._refreshing | {key}
            return None, True

    def resolve_deployment(
        self,
        deployment: _DeploymentT,
        request_kwargs: Mapping[str, object] | None = None,
    ) -> _DeploymentT:
        eligible: Final = self._eligible(deployment)
        if eligible is None:
            return deployment
        url, key, deployment_mapping = eligible
        host, port = key
        now: Final = self.clock()
        session_id: Final = self._session_id(request_kwargs)
        retry_count: Final = self._request_retry_count(request_kwargs)
        cached, should_refresh = self._begin_refresh(key, now)
        if cached is None and not should_refresh:
            return deployment
        if cached is None:
            lookup: Final = self._dns_executor.submit(
                socket.getaddrinfo, host, port, type=socket.SOCK_STREAM, flags=socket.AI_ADDRCONFIG
            )
            lookup.add_done_callback(lambda done: self._finish_refresh(key, done))
            try:
                picks_pod: Final = self._record_lookup(key, self._await_lookup(key, host, lookup))
            finally:
                self._end_refresh(key)
            if not picks_pod:
                return deployment
        return self._deployment_with_cached_ip(
            deployment,
            deployment_mapping,
            key,
            url,
            now,
            session_id,
            retry_count,
            self._cooled_ips_sync(key, _deployment_id(deployment_mapping)),
        )

    async def async_resolve_deployment(
        self,
        deployment: _DeploymentT,
        request_kwargs: Mapping[str, object] | None = None,
    ) -> _DeploymentT:
        eligible: Final = self._eligible(deployment)
        if eligible is None:
            return deployment
        url, key, deployment_mapping = eligible
        host, port = key
        now: Final = self.clock()
        session_id: Final = self._session_id(request_kwargs)
        retry_count: Final = self._request_retry_count(request_kwargs)
        cached, should_refresh = self._begin_refresh(key, now)
        if cached is None and not should_refresh:
            return deployment
        if cached is None:
            lookup: Final = asyncio.ensure_future(
                asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_ADDRCONFIG)
            )
            lookup.add_done_callback(lambda done: self._finish_refresh(key, done))
            try:
                picks_pod: Final = self._record_lookup(key, await self._await_async_lookup(key, host, lookup))
            finally:
                self._end_refresh(key)
            if not picks_pod:
                return deployment
        return self._deployment_with_cached_ip(
            deployment,
            deployment_mapping,
            key,
            url,
            now,
            session_id,
            retry_count,
            await self._async_cooled_ips(key, _deployment_id(deployment_mapping)),
        )

    async def async_lookup_pods(self, deployment: object) -> KubernetesPodLookup | None:
        eligible: Final = self._eligible(deployment)
        if eligible is None:
            return None
        _, (host, port), _ = eligible
        result: Final = await self._async_getaddrinfo(host, port)
        if isinstance(result, OSError):
            if isinstance(result, socket.gaierror) and self._is_authoritative_no_pods(result):
                return KubernetesPodLookup(service_host=host, port=port, pod_ips=(), error=None)
            return KubernetesPodLookup(service_host=host, port=port, pod_ips=(), error=str(result))
        return KubernetesPodLookup(service_host=host, port=port, pod_ips=self._pod_ips(result), error=None)

    def pod_for_call(self, deployment: object, call_litellm_params: object) -> KubernetesPod | None:
        eligible: Final = self._eligible(deployment)
        if self._cooldowns is None or eligible is None or not isinstance(call_litellm_params, Mapping):
            return None
        call_api_base: Final = _CALL_PARAMS_ADAPTER.validate_python(call_litellm_params).get("api_base")
        if not isinstance(call_api_base, str):
            return None
        _, (host, port), mapping = eligible
        deployment_id: Final = _deployment_id(mapping)
        try:
            pod_ip: Final = httpx.URL(call_api_base).host
        except httpx.InvalidURL:
            return None
        if deployment_id is None or not self._is_ip_literal(pod_ip):
            return None
        return KubernetesPod(deployment_id=deployment_id, service_host=host, port=port, ip=pod_ip)

    def pod_scope(self, pod: KubernetesPod) -> PodScope:
        key: Final = (pod.service_host, pod.port)
        with self._lock:
            cached: Final = self._cache.get(key)
        sibling_ips: Final = () if cached is None else tuple(ip for ip in cached.ips if ip != pod.ip)
        reachable: Final = tuple(ip for ip in sibling_ips if not self._proxy_bypasses_only_service_host(key, ip))
        return {"pod": pod.counter_id, "pod_siblings": tuple(replace(pod, ip=ip).counter_id for ip in reachable)}

    def _cached_pods(self, key: _CacheKey, deployment_id: str | None) -> Mapping[str, str]:
        if deployment_id is None:
            return MappingProxyType({})
        with self._lock:
            cached: Final = self._cache.get(key)
        ips: Final = () if cached is None else cached.ips
        host, port = key
        return MappingProxyType({KubernetesPod(deployment_id, host, port, ip).counter_id: ip for ip in ips})

    def _cooled_ips_sync(self, key: _CacheKey, deployment_id: str | None) -> frozenset[str]:
        pods: Final = self._cached_pods(key, deployment_id)
        if self._cooldowns is None or not pods:
            return frozenset()
        return _cooled_ips(pods, self._cooldowns.active_sync(tuple(pods)))

    async def _async_cooled_ips(self, key: _CacheKey, deployment_id: str | None) -> frozenset[str]:
        pods: Final = self._cached_pods(key, deployment_id)
        if self._cooldowns is None or not pods:
            return frozenset()
        return _cooled_ips(pods, await self._cooldowns.active(tuple(pods), batch=Batch.NONE))

    def _attempt_candidates(
        self, deployment: object, resolved: object, request: Mapping[str, object], failed_pod: KubernetesPod | None
    ) -> tuple[httpx.URL, _CacheKey, Mapping[str, object], str | None, tuple[str, ...], int, str | None] | None:
        resolved_mapping: Final = as_str_mapping(resolved)
        if resolved is deployment or resolved_mapping is None:
            return None
        eligible: Final = self._eligible(deployment)
        routing: Final = as_str_mapping(resolved_mapping.get(KUBERNETES_POD_ROUTING_KEY))
        if eligible is None or routing is None:
            return None
        url, key, mapping = eligible
        ip: Final = routing.get("pod_ip")
        if not isinstance(ip, str):
            return None
        session: Final = self._session_id(request)
        if session is None:
            return url, key, mapping, None, (ip,), 0, None
        with self._lock:
            cached: Final = self._cache.get(key)
        if cached is None:
            return None
        reachable_ips: Final = tuple(
            address for address in cached.ips if not self._proxy_bypasses_only_service_host(key, address)
        )
        if not reachable_ips:
            return None
        caller: Final = DeploymentAffinityCheck.get_user_key_from_request_kwargs(request)
        scoped_session: Final = f"{len(caller or '')}:{caller or ''}{session}"
        deployment_id: Final = _deployment_id(mapping)
        failed_here: Final = (
            failed_pod is not None
            and failed_pod.deployment_id == deployment_id
            and (failed_pod.service_host, failed_pod.port) == key
        )
        return (
            url,
            key,
            mapping,
            scoped_session,
            _rank_ips(reachable_ips, session),
            self._request_retry_count(request) if failed_here else self._session_retry_count(request, deployment_id),
            failed_pod.ip if failed_here and failed_pod is not None else None,
        )

    def resolve_attempt(
        self,
        deployment: _DeploymentT,
        request: Mapping[str, object],
        attempt: str,
        redis: "RedisCache | None",
        failed_pod: KubernetesPod | None = None,
    ) -> tuple[_DeploymentT, PodReservation | None]:
        resolved: Final = self.resolve_deployment(deployment, request)
        candidates: Final = self._attempt_candidates(deployment, resolved, request, failed_pod)
        if candidates is None:
            return resolved, None
        url, key, mapping, session, ranked, retry, failed_ip = candidates
        cooled: Final = frozenset[str]() if session is None else self._cooled_ips_sync(key, _deployment_id(mapping))
        try:
            reservation: Final = self.pod_sessions.reserve(
                str(key), session, ranked, retry, attempt, redis, cooled, failed_ip
            )
        except Exception as error:  # noqa: BLE001  # Redis is optional for serving a request
            verbose_router_logger.warning("Kubernetes pod reservation failed for %s: %s", key[0], type(error).__name__)
            return resolved, None
        if isinstance(reservation, PodReservationFailure):
            verbose_router_logger.warning("Kubernetes pod reservation failed for %s: %s", key[0], reservation.reason)
            return resolved, None
        return (
            resolved
            if session is None
            else self._with_pod(
                resolved, mapping, key, url, reservation.ip, len(ranked), _selection_kind(session, retry)
            ),
            reservation,
        )

    async def async_resolve_attempt(
        self,
        deployment: _DeploymentT,
        request: Mapping[str, object],
        attempt: str,
        redis: "RedisCache | None",
        failed_pod: KubernetesPod | None = None,
    ) -> tuple[_DeploymentT, PodReservation | None]:
        resolved: Final = await self.async_resolve_deployment(deployment, request)
        candidates: Final = self._attempt_candidates(deployment, resolved, request, failed_pod)
        if candidates is None:
            return resolved, None
        url, key, mapping, session, ranked, retry, failed_ip = candidates
        cooled: Final = (
            frozenset[str]() if session is None else await self._async_cooled_ips(key, _deployment_id(mapping))
        )
        pending: Final = (
            asyncio.create_task(
                self.pod_sessions.async_reserve(str(key), session, ranked, retry, attempt, redis, cooled, failed_ip)
            )
            if redis is not None
            else None
        )
        try:
            reservation: Final = (
                await self.pod_sessions.async_reserve(
                    str(key), session, ranked, retry, attempt, cooled=cooled, failed_ip=failed_ip
                )
                if pending is None
                else await asyncio.shield(pending)
            )
        except asyncio.CancelledError:
            if pending is not None:
                pending.add_done_callback(self._release_cancelled_reservation)
            raise
        except Exception as error:  # noqa: BLE001  # Redis is optional for serving a request
            verbose_router_logger.warning("Kubernetes pod reservation failed for %s: %s", key[0], type(error).__name__)
            return resolved, None
        if isinstance(reservation, PodReservationFailure):
            verbose_router_logger.warning("Kubernetes pod reservation failed for %s: %s", key[0], reservation.reason)
            return resolved, None
        return (
            resolved
            if session is None
            else self._with_pod(
                resolved, mapping, key, url, reservation.ip, len(ranked), _selection_kind(session, retry)
            ),
            reservation,
        )

    def _release_cancelled_reservation(self, pending: asyncio.Task[PodReservation | PodReservationFailure]) -> None:
        if not pending.cancelled() and pending.exception() is None:
            reservation: Final = pending.result()
            if isinstance(reservation, PodReservation):
                _ = release_in_background(self.pod_sessions.async_release(reservation))

    @staticmethod
    def _session_id(request_kwargs: Mapping[str, object] | None) -> str | None:
        if request_kwargs is None:
            return None
        metadata_dicts: Final = tuple(
            cast(Mapping[str, object], metadata)  # cast-ok: runtime dict check precedes metadata lookup
            for metadata in (request_kwargs.get("litellm_metadata"), request_kwargs.get("metadata"))
            if isinstance(metadata, dict)
        )
        if any(metadata.get(SESSION_ID_GENERATED_METADATA_KEY) for metadata in metadata_dicts):
            return None
        caller_session_id: Final = next(
            (
                caller_session
                for metadata in metadata_dicts
                if (caller_session := metadata.get(CALLER_SESSION_ID_METADATA_KEY)) is not None and caller_session != ""
            ),
            None,
        )
        if caller_session_id is not None:
            return str(caller_session_id)
        top_level_session_id: Final = request_kwargs.get("litellm_session_id")
        if top_level_session_id is not None and top_level_session_id != "":
            return str(top_level_session_id)
        metadata_session_id: Final = next(
            (
                session_id
                for metadata in metadata_dicts
                if (session_id := metadata.get("session_id")) is not None and session_id != ""
            ),
            None,
        )
        if metadata_session_id is not None:
            return str(metadata_session_id)
        return None

    @staticmethod
    def _retry_metadata(request_kwargs: Mapping[str, object] | None) -> tuple[int, Mapping[str, object]]:
        buckets: Final = (
            ()
            if request_kwargs is None
            else tuple(
                as_str_mapping(request_kwargs.get(key)) or _NO_METADATA for key in ("litellm_metadata", "metadata")
            )
        )
        return next(
            ((count, bucket) for bucket in buckets if (count := _retry_count_from_metadata(bucket)) is not None),
            (0, _NO_METADATA),
        )

    @classmethod
    def _request_retry_count(cls, request_kwargs: Mapping[str, object] | None) -> int:
        return cls._retry_metadata(request_kwargs)[0]

    @classmethod
    def _session_retry_count(cls, request_kwargs: Mapping[str, object] | None, deployment_id: str | None) -> int:
        count, metadata = cls._retry_metadata(request_kwargs)
        return count if deployment_id is not None and _last_failed_deployment_id(metadata) == deployment_id else 0

    def _eligible(self, deployment: object) -> tuple[httpx.URL, _CacheKey, Mapping[str, object]] | None:
        if not isinstance(deployment, Mapping):
            return None
        typed_deployment: Final = cast(  # cast-ok: runtime Mapping check precedes typed lookup
            Mapping[str, object], deployment
        )
        target: Final = self._target(typed_deployment)
        if target is None:
            return None
        url, host, port, target_deployment = target
        if url.scheme == "https":
            self._warn_https_once(host)
            return None
        if url.scheme != "http" or self._is_ip_literal(host):
            return None
        return (url, (host, port), target_deployment)

    @staticmethod
    def _target(
        deployment_mapping: Mapping[str, object],
    ) -> tuple[httpx.URL, str, int | None, Mapping[str, object]] | None:
        raw_params: Final = deployment_mapping.get("litellm_params")
        if not isinstance(raw_params, Mapping):
            return None
        params: Final = cast(  # cast-ok: runtime Mapping validation precedes the string field checks
            Mapping[str, object], raw_params
        )
        if params.get("kubernetes_pod_discovery") is not True:
            return None
        raw_api_base: Final = params.get("api_base")
        if not isinstance(raw_api_base, str):
            return None
        try:
            url: Final = httpx.URL(raw_api_base)
            host: Final = validated_url_host(url)
        except (httpx.InvalidURL, ValueError):
            return None
        return (url, host, url.port, deployment_mapping)

    def _await_lookup(self, key: _CacheKey, host: str, lookup: _SyncLookup) -> Sequence[_AddressInfo] | OSError:
        try:
            return lookup.result(timeout=self.dns_timeout_seconds)
        except (TimeoutError, concurrent.futures.TimeoutError):
            return self._abandon_lookup(key, host, lookup)
        except OSError as error:
            return error

    async def _await_async_lookup(
        self, key: _CacheKey, host: str, lookup: _AsyncLookup
    ) -> Sequence[_AddressInfo] | OSError:
        try:
            return await asyncio.wait_for(asyncio.shield(lookup), timeout=self.dns_timeout_seconds)
        except (TimeoutError, asyncio.TimeoutError):
            return self._abandon_lookup(key, host, lookup)
        except asyncio.CancelledError:
            self._abandon_lookup(key, host, lookup)
            raise
        except OSError as error:
            return error

    async def _async_getaddrinfo(self, host: str, port: int | None) -> Sequence[_AddressInfo] | OSError:
        lookup: Final = asyncio.get_running_loop().getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_ADDRCONFIG
        )
        try:
            return await asyncio.wait_for(lookup, timeout=self.dns_timeout_seconds)
        except (TimeoutError, asyncio.TimeoutError):
            return socket.gaierror(socket.EAI_AGAIN, f"DNS lookup for {host} exceeded {self.dns_timeout_seconds}s")
        except OSError as error:
            return error

    def _abandon_lookup(
        self,
        key: _CacheKey,
        host: str,
        lookup: _SyncLookup | _AsyncLookup,
    ) -> Sequence[_AddressInfo] | OSError:
        with self._lock:
            if lookup.done():
                return _lookup_outcome(lookup)
            self._timed_out = self._timed_out | {key}
        return socket.gaierror(socket.EAI_AGAIN, f"DNS lookup for {host} exceeded {self.dns_timeout_seconds}s")

    def _end_refresh(self, key: _CacheKey) -> None:
        with self._lock:
            if key not in self._timed_out:
                self._refreshing = self._refreshing - {key}

    def _finish_refresh(
        self,
        key: _CacheKey,
        done: _SyncLookup | _AsyncLookup,
    ) -> None:
        with self._lock:
            timed_out: Final = key in self._timed_out
            self._timed_out = self._timed_out - {key}
            self._refreshing = self._refreshing - {key} if timed_out else self._refreshing
        late_result: Final = _lookup_outcome(done) if timed_out else None
        if late_result is None:
            return
        if not isinstance(late_result, OSError):
            self._store(key, self._pod_ips(late_result), self.clock())
        elif isinstance(late_result, socket.gaierror) and self._is_authoritative_no_pods(late_result):
            self._store(key, (), self.clock())

    def _record_lookup(self, key: _CacheKey, result: Sequence[_AddressInfo] | OSError) -> bool:
        if isinstance(result, OSError):
            if isinstance(result, socket.gaierror) and self._is_authoritative_no_pods(result):
                self._store(key, (), self.clock())
                return False
            self._stamp_failed_refresh(key, self.clock())
            verbose_router_logger.debug("Kubernetes pod discovery DNS refresh failed for %s: %s", key[0], result)
            return True
        ips: Final = self._pod_ips(result)
        self._store(key, ips, self.clock())
        return bool(ips)

    @staticmethod
    def _is_ip_literal(host: str) -> bool:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return False
        return True

    @staticmethod
    def _is_authoritative_no_pods(error: socket.gaierror) -> bool:
        no_pod_errors: Final = (socket.EAI_NONAME, socket.EAI_NODATA)
        return error.errno in no_pod_errors

    @staticmethod
    def _pod_ip(record: _AddressInfo) -> str | None:
        address: Final = record[4][0]
        return address if isinstance(address, str) else None

    @classmethod
    def _pod_ips(cls, records: Sequence[_AddressInfo]) -> tuple[str, ...]:
        addresses: Final = tuple(cls._pod_ip(record) for record in records)
        return tuple(sorted({address for address in addresses if address is not None}))

    def _store(self, key: _CacheKey, ips: tuple[str, ...], resolved_at: float) -> None:
        with self._lock:
            cached: Final = self._cache.get(key)
            cursor: Final = cached.cursor % len(ips) if cached is not None and cached.ips and ips else 0
            self._cache = MappingProxyType(
                {
                    **self._cache,
                    key: _PodSet(ips=ips, resolved_at=resolved_at, last_used_at=resolved_at, cursor=cursor),
                }
            )

    def _stamp_failed_refresh(self, key: _CacheKey, resolved_at: float) -> None:
        with self._lock:
            cached: Final = self._cache.get(key)
            stamped: Final = (
                replace(cached, resolved_at=resolved_at)
                if cached is not None
                else _PodSet(ips=(), resolved_at=resolved_at, last_used_at=resolved_at)
            )
            self._cache = MappingProxyType({**self._cache, key: stamped})

    def _next_ip(
        self,
        key: _CacheKey,
        now: float,
        session_id: str | None,
        retry_count: int,
        cooled: frozenset[str],
    ) -> _PodSelection | None:
        with self._lock:
            cached: Final = self._cache.get(key)
            if cached is None or not cached.ips:
                return None
            pod_count: Final = len(cached.ips)
            ip: Final = (
                _first_live_ip(cached.ips, cached.cursor, cooled)
                if session_id is None
                else _first_live_ip(_rank_ips(cached.ips, session_id), retry_count, cooled)
            )
            next_cursor: Final = (cached.ips.index(ip) + 1) % pod_count if session_id is None else cached.cursor
            self._cache = MappingProxyType(
                {
                    **self._cache,
                    key: replace(cached, cursor=next_cursor, last_used_at=max(cached.last_used_at, now)),
                }
            )
            return ip, pod_count, _selection_kind(session_id, retry_count)

    def _deployment_with_cached_ip(
        self,
        deployment: _DeploymentT,
        deployment_mapping: Mapping[str, object],
        key: _CacheKey,
        url: httpx.URL,
        now: float,
        session_id: str | None,
        retry_count: int,
        cooled: frozenset[str],
    ) -> _DeploymentT:
        selection: Final = self._next_ip(key, now, session_id, retry_count, cooled)
        if selection is None:
            return deployment
        ip, pod_count, selection_kind = selection
        if self._proxy_bypasses_only_service_host(key, ip):
            self._warn_proxy_once(key[0])
            return deployment
        return self._with_pod(deployment, deployment_mapping, key, url, ip, pod_count, selection_kind)

    @staticmethod
    def _with_pod(
        deployment: _DeploymentT,
        deployment_mapping: Mapping[str, object],
        key: _CacheKey,
        url: httpx.URL,
        ip: str,
        pod_count: int,
        selection_kind: _PodSelectionKind,
    ) -> _DeploymentT:
        params: Final = deployment_mapping.get("litellm_params")
        if not isinstance(params, Mapping):
            return deployment
        typed_params: Final = cast(  # cast-ok: runtime Mapping validation precedes the copied provider parameters
            Mapping[str, object], params
        )
        return cast(  # cast-ok: resolving produces a copied dict for the selector's Mapping type
            _DeploymentT,
            {
                **deployment_mapping,
                "litellm_params": {**typed_params, "api_base": str(url.copy_with(host=ip))},
                KUBERNETES_POD_ROUTING_KEY: {
                    "service_host": key[0],
                    "pod_ip": ip,
                    "pod_count": pod_count,
                    "selection": selection_kind,
                },
            },
        )

    def _proxy_bypasses_only_service_host(self, key: _CacheKey, ip: str) -> bool:
        proxies: Final = self.proxy_environment()
        if not (proxies.get("http") or proxies.get("all")):
            return False
        proxy_bypass_environment: Final = cast(  # cast-ok: stdlib helper accepts the supplied proxy mapping
            Callable[[str, dict[str, str]], bool],
            urllib.request.proxy_bypass_environment,  # pyright: ignore[reportAttributeAccessIssue]  # typeshed gap
        )
        no_proxy: Final = proxies.get("no", "")
        entries: Final = tuple(entry.strip() for entry in no_proxy.split(","))
        host: Final = key[0]
        port: Final = key[1] if key[1] is not None else 80
        bracketed_ip: Final = f"[{ip}]" if ipaddress.ip_address(ip).version == 6 else ip
        service_bypassed: Final = "*" in entries or any(
            proxy_bypass_environment(candidate, dict(proxies)) for candidate in (host, f"{host}:{port}")
        )
        pod_bypassed: Final = any(
            proxy_bypass_environment(candidate, dict(proxies)) for candidate in (ip, f"{bracketed_ip}:{port}")
        )
        return service_bypassed and not pod_bypassed

    def _warn_https_once(self, host: str) -> None:
        with self._lock:
            should_warn: Final = host not in self._https_warning_hosts
            if should_warn:
                self._https_warning_hosts = self._https_warning_hosts | {host}
        if should_warn:
            verbose_router_logger.warning(
                "Kubernetes pod discovery is disabled for HTTPS host %s because substituting an IP "
                "breaks TLS hostname verification",
                host,
            )

    def _warn_proxy_once(self, host: str) -> None:
        with self._lock:
            should_warn: Final = host not in self._proxy_warning_hosts
            if should_warn:
                self._proxy_warning_hosts = self._proxy_warning_hosts | {host}
        if should_warn:
            verbose_router_logger.warning(
                "Kubernetes pod discovery keeps the service hostname %s: NO_PROXY exempts it but not its pod IPs",
                host,
            )


def _rank_ips(ips: tuple[str, ...], session: str) -> tuple[str, ...]:
    prefix: Final = _session_hash_prefix(session)

    def rank(address: str) -> tuple[int, str]:
        candidate: Final = prefix.copy()
        candidate.update(address.encode())
        return -int.from_bytes(candidate.digest(), "big"), address

    return tuple(sorted(ips, key=rank))


def _first_live_ip(ips: tuple[str, ...], position: int, cooled: frozenset[str]) -> str:
    start: Final = position % len(ips)
    rotated: Final = ips[start:] + ips[:start]
    return next((ip for ip in rotated if ip not in cooled), rotated[0])


def _deployment_id(deployment: Mapping[str, object]) -> str | None:
    model_info: Final = as_str_mapping(deployment.get("model_info"))
    deployment_id: Final = None if model_info is None else model_info.get("id")
    return deployment_id if isinstance(deployment_id, str) else None


def _cooled_ips(pods: Mapping[str, str], active: "ActiveCooldowns") -> frozenset[str]:
    return frozenset(pods[pod_id] for pod_id, _ in active if pod_id in pods)


def _selection_kind(session: str | None, retry: int) -> _PodSelectionKind:
    if session is None:
        return "round_robin"
    return "session_affinity_retry" if retry > 0 else "session_affinity"


class _HasPodDiscovery(Protocol):
    kubernetes_pod_discovery: KubernetesPodDiscovery


_P = ParamSpec("_P")
_R = TypeVar("_R")
_S = TypeVar("_S", bound=_HasPodDiscovery)


def _request_kwargs_from_call(
    signature: inspect.Signature,
    *args: object,
    **kwargs: object,  # kwargs-ok: forwards the call to Signature.bind_partial
) -> Mapping[str, object] | None:
    try:
        bound_arguments: Final = cast(  # cast-ok: Signature arguments use string parameter names
            Mapping[str, object],
            signature.bind_partial(*args, **kwargs).arguments,
        )
        request_kwargs: Final = bound_arguments.get(
            "request_kwargs",
            kwargs.get("request_kwargs"),
        )
    except TypeError:
        return _mapping_request_kwargs(kwargs.get("request_kwargs"))
    return _mapping_request_kwargs(request_kwargs)


def _mapping_request_kwargs(request_kwargs: object) -> Mapping[str, object] | None:
    if not isinstance(request_kwargs, Mapping):
        return None
    return cast(  # cast-ok: router selector request kwargs use string keys
        Mapping[str, object],
        request_kwargs,
    )


def resolve_pods_after_bound(
    fn: Callable[_P, _R],
    discovery: KubernetesPodDiscovery,
) -> Callable[_P, _R]:
    signature: Final = inspect.signature(fn)

    @wraps(fn)
    def wrapped(
        *args: _P.args,
        **kwargs: _P.kwargs,  # kwargs-ok: ParamSpec forwards the wrapped call signature
    ) -> _R:
        deployment: Final = fn(*args, **kwargs)
        return discovery.resolve_deployment(
            deployment,
            _request_kwargs_from_call(signature, *args, **kwargs),
        )

    return wrapped


def async_resolve_pods_after_bound(
    fn: Callable[_P, Awaitable[_R]],
    discovery: KubernetesPodDiscovery,
) -> Callable[_P, Coroutine[object, object, _R]]:
    signature: Final = inspect.signature(fn)

    @wraps(fn)
    async def wrapped(
        *args: _P.args,
        **kwargs: _P.kwargs,  # kwargs-ok: ParamSpec forwards the wrapped call signature
    ) -> _R:
        deployment: Final = await fn(*args, **kwargs)
        return await discovery.async_resolve_deployment(
            deployment,
            _request_kwargs_from_call(signature, *args, **kwargs),
        )

    return wrapped
