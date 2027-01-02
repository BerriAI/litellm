"""
Redis Cache implementation

Has 4 primary methods:
    - set_cache
    - get_cache
    - async_set_cache
    - async_get_cache
"""

import ast
import asyncio
import functools
import hashlib
import inspect
import itertools
import json
import logging
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from types import FrameType, MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeVar, cast
from weakref import WeakValueDictionary

from pydantic import TypeAdapter

import litellm
from litellm._logging import print_verbose, verbose_logger
from litellm.constants import (
    DEFAULT_REDIS_MAJOR_VERSION,
    REDIS_TIMEOUT_LOG_INTERVAL,
)
from litellm.integrations.otel.runtime import background_job_span
from litellm.litellm_core_utils.core_helpers import as_object_list, get_parent_otel_span_from_kwargs, has_attributes
from litellm.litellm_core_utils.coroutine_checker import coroutine_checker
from litellm.redis.store_settings import RedisStoreSettings, breaker_settings
from litellm.types.caching import (
    RedisPipelineIncrementOperation,
    RedisPipelineLpopOperation,
    RedisPipelineRpushOperation,
)
from litellm.types.services import ServiceTypes

from .base_cache import BaseCache
from .evicted_client_closer import running_loop_token
from .loop_scoped_clients import LoopScopedClients

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span
    from redis.asyncio import Redis, RedisCluster
    from redis.asyncio.client import Pipeline
    from redis.asyncio.cluster import ClusterPipeline

    from litellm._service_logger import ServiceLogging
    from litellm.rust_bridge._rust import RedisBreaker, RustAdmission

    pipeline = Pipeline[bytes | str]
    cluster_pipeline = ClusterPipeline[bytes | str]
    async_redis_client = Redis[bytes | str]
    async_redis_cluster_client = RedisCluster[bytes | str]
    Span = _Span
else:
    pipeline = Any
    cluster_pipeline = Any
    async_redis_client = Any
    async_redis_cluster_client = Any
    Span = Any

_KEPT_CLUSTER_CLIENTS: Final[LoopScopedClients[async_redis_cluster_client]] = LoopScopedClients()


class _SyncRedisEval(Protocol):
    def eval(self, script: str, numkeys: int, *args: str | int) -> object: ...


class _AsyncRedisCommands(Protocol):
    """Async redis commands this cache issues.

    redis-py's type stubs omit these methods on RedisCluster, so the union returned by
    init_async_client() is untyped at every call site without this protocol.
    """

    def ping(self) -> Awaitable[bool]: ...

    def delete(self, *names: str) -> Awaitable[int]: ...

    def ttl(self, name: str) -> Awaitable[int]: ...

    def expire(self, name: str, time: int) -> Awaitable[bool]: ...

    def rpush(self, name: str, *values: str | bytes | float) -> Awaitable[int]: ...

    def lpop(self, name: str, count: int | None = None) -> Awaitable[object]: ...

    def llen(self, name: str) -> Awaitable[int]: ...

    def getrange(self, key: str, start: int, end: int) -> Awaitable[object]: ...

    def set(
        self, name: str, value: str | bytes, *, ex: int | None = None, xx: bool = False, get: bool = False
    ) -> Awaitable[object]: ...

    def getset(self, name: str, value: str | bytes) -> Awaitable[object]: ...

    def pipeline(self, transaction: bool = True) -> "Pipeline[bytes | str]": ...

    def eval(self, script: str, numkeys: int, *keys_and_args: str | bytes | float) -> Awaitable[object]: ...


class _AsyncLuaScript(Protocol):
    def __call__(
        self, keys: Sequence[str], args: Sequence[str | bytes | int | float], client: object
    ) -> Awaitable[object]: ...


class _SupportsRegisterScript(Protocol):
    def register_script(self, script: str, /) -> _AsyncLuaScript: ...


class _SupportsScriptLoad(Protocol):
    def script_load(self, script: str, /) -> object: ...

    def evalsha(self, sha: object, numkeys: int, /, *keys_and_args: str | bytes | float) -> Awaitable[object]: ...


_GENERIC_CALLER_MODULES: Final = frozenset(
    {
        __name__,
        "litellm.caching.dual_cache",
        "litellm.caching.caching",
        "litellm.rust_bridge.execution",
        "contextlib",
    }
)
_GENERIC_CALLER_FRAME_NAMES: Final = frozenset(
    {
        "<lambda>",
        "wrapper",
        "_run_under_circuit_breaker",
        "_run_under_circuit_breaker_sync",
        "get_cache",
        "set_cache",
        "async_get_cache",
        "async_set_cache",
        "async_batch_get_cache",
        "async_batch_get_cache_shared",
        "async_set_cache_pipeline",
        "async_increment_cache",
        "async_delete_cache",
    }
)
_CALL_STACK_END_MODULES: Final = ("asyncio", "concurrent", "threading")

_INCREMENT_WITH_FLOOR_LUA: Final = (
    "local count = redis.call('INCRBY', KEYS[1], ARGV[1]) "
    "if count < 0 then count = redis.call('INCRBY', KEYS[1], -count) end "
    "if redis.call('TTL', KEYS[1]) < 0 then redis.call('EXPIRE', KEYS[1], ARGV[2]) end "
    "return count"
)

_INCREMENT_IF_PRESENT_LUA: Final = (
    "if redis.call('EXISTS', KEYS[1]) == 0 then return false end return redis.call('INCRBYFLOAT', KEYS[1], ARGV[1])"
)

_LUA_COUNT: Final = TypeAdapter(int)
_LUA_OPTIONAL_TOTAL: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)
_OPTIONAL_COUNTS: Final = TypeAdapter(tuple[int | None, ...])
_GETRANGE_REPLY: Final[TypeAdapter[bytes | str]] = TypeAdapter(bytes | str)
_SET_GET_REPLY: Final[TypeAdapter[bytes | str | None]] = TypeAdapter(bytes | str | None)
_PIPELINE_REPLIES: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def _bytes_items(value: object) -> tuple[bytes, ...] | None:
    listed: Final = as_object_list(value)
    if listed is None:
        return None
    byte_items: Final = tuple(item for item in listed if isinstance(item, bytes))
    return byte_items if len(byte_items) == len(listed) else None


def _decoded_counts(values: Sequence[bytes | str | None]) -> tuple[int | None, ...]:
    return _OPTIONAL_COUNTS.validate_python(
        tuple(value.decode("utf-8") if isinstance(value, bytes) else value for value in values)
    )


def _is_generic_caller_frame(frame: FrameType) -> bool:
    module: Final = frame.f_globals.get("__name__")
    return module in _GENERIC_CALLER_MODULES or frame.f_code.co_name in _GENERIC_CALLER_FRAME_NAMES


def _ends_call_stack(frame: FrameType) -> bool:
    module: Final = frame.f_globals.get("__name__")
    return isinstance(module, str) and module.startswith(_CALL_STACK_END_MODULES)


def _caller_frames(first: FrameType) -> Iterator[FrameType]:
    frame: FrameType | None = first
    while frame is not None and not _ends_call_stack(frame):
        yield frame
        frame = frame.f_back


def _get_caller_frame(frame: FrameType | None) -> FrameType | None:
    if frame is None or frame.f_back is None:
        return None
    return frame.f_back.f_back


def _get_call_stack_info(num_frames: int = 2) -> str:
    """
    Get the function names of the nearest meaningful callers of the cache method.

    Frames that merely forward the call (this module's circuit-breaker guards, the
    cache facades, generic cache verbs) are skipped, and the walk stops at the event
    loop, so the chain names the litellm code that wanted the call, or ``unknown``
    when nothing but forwarding frames is found.

    Args:
        num_frames: Number of previous frames to include (default: 2)

    Returns:
        A string with format "caller_function [<- grandparent_function]"
    """
    try:
        first: Final = _get_caller_frame(inspect.currentframe())
        if first is None:
            return "unknown"
        frames: Final = _caller_frames(first)
        leading: Final = tuple(itertools.islice(frames, num_frames))
        leading_names: Final = tuple(frame.f_code.co_name for frame in leading if not _is_generic_caller_frame(frame))
        further_names: Final = tuple(
            itertools.islice(
                (frame.f_code.co_name for frame in frames if not _is_generic_caller_frame(frame)),
                num_frames - len(leading_names),
            )
        )
        function_names: Final = leading_names + further_names

        return " <- ".join(function_names) if function_names else "unknown"
    except Exception:
        return "unknown"


_RedisCallResult = TypeVar("_RedisCallResult")


_swallowed_redis_failures: Final[ContextVar[int]] = ContextVar("litellm_swallowed_redis_failures", default=0)


def _opaque_kwarg_key(value: object) -> str:
    return f"{type(value).__name__}-{id(value)}"


_CLUSTER_ONLY_CONNECTION_KWARGS: Final[frozenset[str]] = frozenset({"response_callbacks"})


def _node_connection_kwargs(connection_kwargs: Mapping[str, object]) -> MappingProxyType[str, object]:
    return MappingProxyType(
        {key: value for key, value in connection_kwargs.items() if key not in _CLUSTER_ONLY_CONNECTION_KWARGS}
    )


def _cluster_node_pubsub_client(  # pyright: ignore[reportUnknownParameterType]  # redis generics
    cluster: async_redis_cluster_client,  # pyright: ignore[reportUnknownParameterType]  # redis generics
) -> async_redis_client:
    """Plain async client on one cluster node; classic PUBLISH/SUBSCRIBE is broadcast cluster-wide."""
    from redis.asyncio import ConnectionPool, Redis

    node: Final = cluster.get_default_node() or next(iter(cluster.nodes_manager.startup_nodes.values()), None)
    if node is None:  # pyright: ignore[reportUnnecessaryComparison]  # get_default_node is None before cluster init
        raise ValueError("cannot derive a pub/sub client: redis cluster has no default node and no startup nodes")
    node_kwargs: Final = _node_connection_kwargs(cluster.connection_kwargs)
    pool: Final = ConnectionPool(host=node.host, port=node.port, **node_kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType]  # cluster kwargs validated by redis-py at runtime
    return Redis.from_pool(pool)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # redis generics


@functools.lru_cache(maxsize=1)
def _redis_health_error_types() -> tuple[type, ...]:
    """Exception types that mean the Redis backend itself is unhealthy.

    Command and data errors say nothing about connectivity: an INCR against a non-numeric
    value or an undecodable cached entry is a request problem, and counting those would let
    a caller trip the shared breaker on demand, dropping rate limiting to per-process
    counters that spreading traffic across replicas can outrun.

    Imported lazily because this module is reachable from a base ``import litellm`` while
    redis is not a base dependency.
    """
    from redis.exceptions import BusyLoadingError, ClusterDownError
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import TimeoutError as RedisTimeoutError

    return (RedisConnectionError, RedisTimeoutError, BusyLoadingError, ClusterDownError, OSError, asyncio.TimeoutError)


def _is_redis_health_failure(exc: BaseException) -> bool:
    """True when ``exc`` indicates Redis is unreachable rather than the request being bad."""
    try:
        return isinstance(exc, _redis_health_error_types())
    except ImportError:
        return True


@functools.lru_cache(maxsize=1)
def _redis_timeout_error_types() -> tuple[type, ...]:
    """Health failures that are timeouts rather than unambiguous connectivity errors.

    ``builtins.TimeoutError`` covers ``socket.timeout`` (an alias since py3.10) and, from
    py3.11, ``asyncio.TimeoutError``; on py3.10 ``asyncio.TimeoutError`` is still its own
    class, so it is listed explicitly. ``redis.exceptions.TimeoutError`` subclasses neither.
    ``MaxConnectionsError`` is the async cluster client's pool-exhausted signal (its nodes have
    no blocking pool, so it is raised instantly instead of after a wait): a busy pool, not a
    dead Redis, like the standalone pool's chained wait timeout.
    """
    try:
        from redis import exceptions as redis_exceptions
    except ImportError:
        return (TimeoutError, asyncio.TimeoutError)
    max_connections_error: Final = cast(  # cast-ok: types-redis 4.6 stubs predate MaxConnectionsError
        "type[Exception]",
        redis_exceptions.MaxConnectionsError,  # pyright: ignore[reportAttributeAccessIssue]  # types-redis 4.6 stubs predate it
    )
    return (redis_exceptions.TimeoutError, TimeoutError, asyncio.TimeoutError, max_connections_error)


_MAX_EXCEPTION_CAUSE_DEPTH: Final = 20


def _explicit_causes(exc: BaseException) -> Iterator[BaseException]:
    current = exc  # rebind-ok: advances one link per iteration of the bounded walk
    for _ in range(_MAX_EXCEPTION_CAUSE_DEPTH):
        yield current
        if current.__cause__ is None:
            return
        current = current.__cause__


def is_redis_timeout_failure(exc: BaseException) -> bool:
    """True when ``exc`` or any exception it was explicitly raised ``from`` is a timeout.

    redis-py's blocking pool reports a pool wait timeout as ``ConnectionError`` chained from
    ``asyncio.TimeoutError``, which is a busy pool rather than an unreachable Redis.
    """
    timeout_types: Final = _redis_timeout_error_types()
    return any(isinstance(link, timeout_types) for link in _explicit_causes(exc))


@dataclass(frozen=True, slots=True)
class RedisHealth:
    """The breaker a ``RedisCache`` shares with every other cache and native client on its Redis."""

    breaker: "RedisBreaker"
    service_logger: "ServiceLogging"

    def failed(self, settles: "RedisBreaker | RustAdmission", exc: BaseException) -> None:
        timeout: Final = is_redis_timeout_failure(exc)
        settles.record_failure(timeout)
        self.service_logger.redis_breaker_hook(
            transitions_to=None, failure_class="timeout" if timeout else "connectivity"
        )


def _record_swallowed_redis_failure(health: RedisHealth | None, exc: BaseException) -> None:
    """Record a Redis failure that the calling method is about to swallow.

    The marker is a ContextVar rather than a counter on the breaker because breakers are
    shared by every concurrent caller. A plain shared counter cannot tell "my call failed"
    from "some other in-flight call failed", so a success overlapping someone else's
    failure would be discarded and a Redis that is answering would still be evicted.
    asyncio gives each task its own copy of the context, so this is per-call.
    """
    if health is None or not _is_redis_health_failure(exc):
        return
    health.failed(health.breaker, exc)
    _swallowed_redis_failures.set(_swallowed_redis_failures.get() + 1)


def redis_breaker_state_counts() -> Mapping[str, int]:
    """How many live Redis circuit breakers sit in each state, for the Prometheus services logger.

    Each Redis has one breaker, which every ``RedisCache`` and native client on it shares."""
    from litellm.rust_bridge._rust import redis_breaker_states

    return MappingProxyType(dict(Counter(redis_breaker_states())))


class RedisCircuitBreakerOpenError(Exception):
    pass


class RedisTimeoutLogThrottle:
    """Admits one Redis timeout log line per interval and counts the timeouts it suppressed in between."""

    def __init__(self, interval: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.interval = interval
        self._clock = clock
        self._lock = threading.Lock()
        self._last_logged_at: float | None = None
        self._suppressed = 0

    def admit(self) -> int | None:
        """Return the number of timeouts suppressed since the last admitted line, or None to suppress this one."""
        with self._lock:
            now: Final = self._clock()
            if self._last_logged_at is not None and now - self._last_logged_at < self.interval:
                self._suppressed += 1
                return None
            suppressed: Final = self._suppressed
            self._suppressed = 0
            self._last_logged_at = now
            return suppressed


redis_timeout_log_throttle: Final = RedisTimeoutLogThrottle(REDIS_TIMEOUT_LOG_INTERVAL)


# redis-py annotates every failed pipeline command with the command it sent,
# arguments included: ``Command # 1 (SET <key> <value> EX 60) of pipeline caused
# error: <server error>`` (``Pipeline.annotate_exception`` in redis/client.py,
# redis/asyncio/client.py and redis/cluster.py). ``uv.lock`` pins a redis-py
# whose ``annotate_exception`` does not truncate that text at all, so
# ``str(exc)`` carries the whole cache key and the serialized prompt/response
# into every sink this exception reaches.
#
# ``command`` is matched greedily so the split happens at the LAST
# " of pipeline caused error: ", which is the one redis-py wrote. A cache value
# containing that literal text therefore cannot shift the boundary and smuggle
# itself into the part that is kept.
_PIPELINE_COMMAND_ANNOTATION: Final = re.compile(
    r"^Command # (?P<index>\d+) \((?P<command>.*)\) of pipeline caused error: (?P<detail>.*)$",
    re.DOTALL,
)

_REDACTED: Final = "<redacted>"


def redact_redis_error(exc: BaseException) -> str:
    """``str(exc)`` with any redis-py pipeline command arguments removed.

    Only the command name is kept (``SET``, ``INCRBY``, ...) because that is the
    part with diagnostic value; the key and value that follow it are not. The
    trailing detail is the server's own error string ("WRONGTYPE ...", "OOM
    ..."), which redis never echoes argument data into, so it is preserved.

    Messages that are not pipeline annotations are returned unchanged: redis-py
    builds those from the server reply alone.
    """
    message: Final = str(exc)
    match: Final = _PIPELINE_COMMAND_ANNOTATION.match(message)
    if match is None:
        return message
    command_name: Final = match["command"].split(" ", 1)[0].strip() or _REDACTED
    return f"Command # {match['index']} ({command_name} {_REDACTED}) of pipeline caused error: {match['detail']}"


def log_redis_failure(
    logger: logging.Logger, level: int, message: str, exc: BaseException, with_traceback: bool = False
) -> None:
    # Every Redis failure line in this module goes through here, so redacting
    # once covers all of them -- and any call site added later.
    reason: Final = redact_redis_error(exc)
    if isinstance(exc, RedisCircuitBreakerOpenError):
        logger.debug("%s: %s", message, reason, stacklevel=2)
        return
    exc_info: Final = (
        (Exception, Exception(f"{type(exc).__name__}: {reason}"), exc.__traceback__) if with_traceback else None
    )
    if not is_redis_timeout_failure(exc):
        logger.log(level, "%s: %s", message, reason, exc_info=exc_info, stacklevel=2)
        return
    suppressed: Final = redis_timeout_log_throttle.admit()
    if suppressed is None:
        logger.debug("%s: %s", message, reason, stacklevel=2)
        return
    if suppressed == 0:
        logger.log(level, "%s: %s", message, reason, exc_info=exc_info, stacklevel=2)
        return
    logger.log(
        level,
        "%s: %s (%d more Redis timeouts since the previous Redis timeout line were logged at DEBUG)",
        message,
        reason,
        suppressed,
        exc_info=exc_info,
        stacklevel=2,
    )


@dataclass(frozen=True, slots=True)
class _BreakerAdmission:
    admission: "RustAdmission"
    swallowed_before: int


def _enter_circuit_breaker(health: RedisHealth | None, name: str) -> _BreakerAdmission | None:
    """Reject the call if the breaker is open, else hold the admission its outcome settles."""
    if health is None:
        return None
    admission: Final = health.breaker.admit()
    if admission is None:
        raise RedisCircuitBreakerOpenError(f"Redis circuit breaker is open — skipping {name}")
    return _BreakerAdmission(admission=admission, swallowed_before=_swallowed_redis_failures.get())


@functools.lru_cache(maxsize=1)
def _redis_reply_error_types() -> tuple[type[Exception], type[Exception]]:
    from redis.exceptions import ReadOnlyError, ResponseError

    return ResponseError, ReadOnlyError


async def _set_existing_reply(commands: _AsyncRedisCommands, name: str, value: str, ttl: int | None) -> object:
    try:
        return await commands.set(name, value, ex=ttl, xx=True, get=True)
    except _redis_reply_error_types()[0]:
        return await _getset_existing_before_redis_6_2(commands, name, value, ttl)


def _transaction_or_cluster_pipeline(commands: _AsyncRedisCommands) -> "Pipeline[bytes | str]":
    from redis.exceptions import RedisClusterException

    try:
        return commands.pipeline(transaction=True)
    except RedisClusterException:
        return commands.pipeline(transaction=False)


async def _getset_existing_before_redis_6_2(
    commands: _AsyncRedisCommands, name: str, value: str, ttl: int | None
) -> object:
    async with _transaction_or_cluster_pipeline(commands) as pipe:
        pipe.getset(name, value)
        if ttl is not None:
            pipe.expire(name, ttl)
        replies: Final = _PIPELINE_REPLIES.validate_python(await pipe.execute())
    previous: Final = replies[0]
    if previous is None:
        await commands.delete(name)
    return previous


def _is_redis_reply(exc: BaseException) -> bool:
    """A reply that proves Redis answers. A replica refusing a write is the old primary mid-failover, so it does not."""
    try:
        reply, failover = _redis_reply_error_types()
    except ImportError:
        return False
    return isinstance(exc, reply) and not isinstance(exc, failover)


def _fail_circuit_breaker(health: RedisHealth | None, admission: _BreakerAdmission | None, exc: BaseException) -> None:
    if health is None or admission is None:
        return
    if _is_redis_health_failure(exc):
        health.failed(admission.admission, exc)
        return
    if _is_redis_reply(exc):
        _exit_circuit_breaker(admission)


def _exit_circuit_breaker(admission: _BreakerAdmission | None) -> None:
    """Record success only when nothing failed while the call ran.

    Several Redis methods catch their own connection errors and return a default, so a
    method that returned is not on its own proof of a healthy Redis. The admission itself
    ignores a success once the breaker has moved since it admitted the call.
    """
    if admission is None or _swallowed_redis_failures.get() != admission.swallowed_before:
        return
    admission.admission.record_success()


async def _run_under_circuit_breaker(
    health: RedisHealth | None,
    name: str,
    call: Callable[[], Awaitable[_RedisCallResult]],
) -> _RedisCallResult:
    """Run one Redis coroutine under a circuit breaker.

    Shared by the method decorator and the Lua script executor so both feed the same
    health signal.
    """
    admission: Final = _enter_circuit_breaker(health, name)
    try:
        result: Final = await call()
    except Exception as e:
        _fail_circuit_breaker(health, admission, e)
        raise
    _exit_circuit_breaker(admission)
    return result


def _run_under_circuit_breaker_sync(
    health: RedisHealth | None,
    name: str,
    call: Callable[[], _RedisCallResult],
) -> _RedisCallResult:
    """Run one blocking Redis call under a circuit breaker, feeding the same health signal as the async path."""
    admission: Final = _enter_circuit_breaker(health, name)
    try:
        result: Final = call()
    except Exception as e:
        _fail_circuit_breaker(health, admission, e)
        raise
    _exit_circuit_breaker(admission)
    return result


async def _run_without_tripping_breaker(
    health: RedisHealth | None,
    name: str,
    call: Callable[[], Awaitable[_RedisCallResult]],
) -> _RedisCallResult:
    """A failure is uncounted while the breaker stays closed, so a background poll that repeats every second cannot
    open it during a short Redis outage. Everything else settles like any call: a success clears the failure streak,
    a failure after another caller opened the breaker delays the recovery probe, and the poll still probes it closed."""
    if health is None or health.breaker.state != "closed":
        return await _run_under_circuit_breaker(health, name, call)
    admission: Final = _enter_circuit_breaker(health, name)
    try:
        result: Final = await call()
    except Exception as e:
        if not (_is_redis_health_failure(e) and health.breaker.state == "closed"):
            _fail_circuit_breaker(health, admission, e)
        raise
    _exit_circuit_breaker(admission)
    return result


def _redis_circuit_breaker_guard(method):
    """
    Decorator for RedisCache async methods.
    Checks the circuit breaker before each call; records success/failure after.
    Does not apply to ping/disconnect/test_connection (health/teardown must always run).

    A returning method is not proof of a healthy Redis: several methods catch their own
    connection errors and return a default so callers degrade rather than fail. Counting
    those as successes reset the failure streak on every request, so the breaker could
    never open and Redis was never taken out of the pool. Success is therefore recorded
    only when no failure was registered while the method ran.
    """

    @functools.wraps(method)
    async def wrapper(self: "RedisCache", *args: object, **kwargs: object):
        async def guarded() -> object:
            return await method(self, *args, **kwargs)

        return await _run_under_circuit_breaker(
            self._health,  # pyright: ignore[reportPrivateUsage]  # the guard is RedisCache's own decorator
            wrapper.__name__,
            lambda: self._admit_async_call(guarded),  # pyright: ignore[reportPrivateUsage]  # same decorator
        )

    return wrapper


def _redis_circuit_breaker_guard_sync(method: Callable[..., _RedisCallResult]) -> Callable[..., _RedisCallResult]:
    return functools.wraps(method)(
        lambda self, *args, **kwargs: _run_under_circuit_breaker_sync(
            self._health, method.__name__, lambda: method(self, *args, **kwargs)
        )
    )


class RedisCache(BaseCache):
    # if users don't provider one, use the default litellm cache

    store_settings: RedisStoreSettings | None = None

    def __init__(
        self,
        host: object = None,
        port: object = None,
        password: object = None,
        redis_flush_size: int | None = 100,
        namespace: str | None = None,
        startup_nodes: Sequence[object] | None = None,  # for redis-cluster
        socket_timeout: float | None = 5.0,  # default 5 second timeout
        **kwargs: object,
    ):
        from litellm._service_logger import ServiceLogging

        from .._redis import get_redis_client, get_redis_connection_pool, merge_redis_kwargs

        redis_kwargs: Final = {}
        if host is not None:
            redis_kwargs["host"] = host
        if port is not None:
            redis_kwargs["port"] = port
        if password is not None:
            redis_kwargs["password"] = password
        if startup_nodes is not None:
            redis_kwargs["startup_nodes"] = startup_nodes
        if socket_timeout is not None:
            redis_kwargs["socket_timeout"] = socket_timeout

        ### HEALTH MONITORING OBJECT ###
        self.service_logger_obj: ServiceLogging = ServiceLogging()
        service_logger_obj: Final = kwargs.get("service_logger_obj")
        if isinstance(service_logger_obj, ServiceLogging):
            self.service_logger_obj = service_logger_obj
            _ = kwargs.pop("service_logger_obj")

        redis_kwargs.update(kwargs)
        self.redis_client = get_redis_client(**redis_kwargs)
        self.redis_async_client: async_redis_client | async_redis_cluster_client | None = None
        self.redis_kwargs = redis_kwargs
        self.async_redis_conn_pool = get_redis_connection_pool(**redis_kwargs)
        self._async_pool_loop_token = running_loop_token()

        # redis namespaces
        self.namespace = namespace
        # for high traffic, we store the redis results in memory and then batch write to redis
        self.redis_batch_writing_buffer: Final = deque[tuple[str, object, int | None]]()
        self._batch_buffer_lock: Final = threading.Lock()
        self._batch_flush_locks: Final = WeakValueDictionary[int | None, asyncio.Lock]()
        if redis_flush_size is None:
            self.redis_flush_size: int = 100
        else:
            self.redis_flush_size = redis_flush_size
        self.redis_version: str = "Unknown"
        try:
            if not coroutine_checker.is_async_callable(self.redis_client):
                self.redis_version = self.redis_client.info()["redis_version"]
        except Exception:
            pass

        from litellm.rust_bridge._rust import RedisBreaker

        store_kwargs: Final = MappingProxyType(merge_redis_kwargs(redis_kwargs))
        breaker_config: Final = breaker_settings()
        self._health: Final = (
            None
            if breaker_config is None
            else RedisHealth(RedisBreaker.for_server(store_kwargs, breaker_config), self.service_logger_obj)
        )
        if self._health is not None:
            self._health.service_logger.redis_breaker_hook(transitions_to=None, failure_class=None)

        self._setup_health_pings()

        if litellm.default_redis_ttl is not None:
            super().__init__(default_ttl=int(litellm.default_redis_ttl))
        else:
            super().__init__()  # defaults to 60s
        self.store_settings = RedisStoreSettings(
            redis_kwargs=store_kwargs,
            namespace=namespace,
            default_ttl=self.default_ttl,
            breaker=breaker_config,
        )

    def _admit_async_call(self, call: Callable[[], Awaitable[_RedisCallResult]]) -> Awaitable[_RedisCallResult]:
        return call()

    def _setup_health_pings(self):
        """Setup async and sync health pings for Redis."""
        # ASYNC HEALTH PING
        try:
            _ = asyncio.get_running_loop().create_task(self.ping())
        except Exception as e:
            if "no running event loop" in str(e):
                verbose_logger.debug("Ignoring async redis ping. No running event loop.")
            else:
                verbose_logger.error(
                    "Error connecting to Async Redis client - %s",
                    e,
                    extra={"error": str(e)},
                )
                self._handle_async_ping_error(e)

        # SYNC HEALTH PING
        try:
            if hasattr(self.redis_client, "ping"):
                self.redis_client.ping()
        except Exception as e:
            verbose_logger.error("Error connecting to Sync Redis client", extra={"error": str(e)})
            self._handle_sync_ping_error(e)

    def _handle_async_ping_error(self, e: Exception):
        """Handle async ping error with service failure hook."""
        try:
            loop: Final = asyncio.get_running_loop()
            start_time: Final = time.time()
            end_time: Final = start_time
            loop.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=end_time - start_time,
                    error=e,
                    call_type="redis_async_ping",
                )
            )
        except Exception:
            pass

    def _handle_sync_ping_error(self, e: Exception):
        """Handle sync ping error with service failure hook."""
        try:
            loop: Final = asyncio.get_running_loop()
            start_time: Final = time.time()
            end_time: Final = start_time
            loop.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=end_time - start_time,
                    error=e,
                    call_type="redis_sync_ping",
                )
            )
        except Exception:
            pass

    def _get_async_client_cache_key(self) -> str:
        """
        Generate a cache key for the async Redis client based on connection parameters.
        This ensures different Redis configurations use different cached clients.
        """
        # Sort keys to ensure consistent hash regardless of parameter order
        sorted_kwargs: Final = sorted(self.redis_kwargs.items())
        kwargs_str: Final = json.dumps(sorted_kwargs, sort_keys=True, default=_opaque_kwarg_key)
        kwargs_hash: Final = hashlib.sha256(kwargs_str.encode()).hexdigest()[:16]
        return f"async-redis-client-{kwargs_hash}"

    def init_async_client(
        self,
    ) -> async_redis_client | async_redis_cluster_client:
        from litellm import in_memory_llm_clients_cache

        cache_key: Final = self._get_async_client_cache_key()
        kept_client: Final = _KEPT_CLUSTER_CLIENTS.get(cache_key)
        cached_client: Final = (
            kept_client if kept_client is not None else in_memory_llm_clients_cache.get_cache(key=cache_key)
        )
        redis_async_client: Final = (
            cast(async_redis_client | async_redis_cluster_client, cached_client)
            if cached_client is not None
            else self._new_async_client(cache_key)
        )
        self.redis_async_client = redis_async_client
        return redis_async_client

    def _new_async_client(self, cache_key: str) -> async_redis_client | async_redis_cluster_client:
        from redis.asyncio import RedisCluster

        from litellm import in_memory_llm_clients_cache

        from .._redis import get_redis_async_client, get_redis_connection_pool

        loop_token: Final = running_loop_token()
        if loop_token != self._async_pool_loop_token:
            self.async_redis_conn_pool = get_redis_connection_pool(**self.redis_kwargs)
            self._async_pool_loop_token = loop_token
        client: Final[async_redis_client | async_redis_cluster_client] = get_redis_async_client(
            connection_pool=self.async_redis_conn_pool, **self.redis_kwargs
        )
        kept_client: Final = _KEPT_CLUSTER_CLIENTS.keep(cache_key, client) if isinstance(client, RedisCluster) else None
        if kept_client is not None:
            return kept_client
        in_memory_llm_clients_cache.set_cache(
            key=cache_key, value=client, litellm_owned_client=isinstance(client, RedisCluster)
        )
        return client

    def init_pubsub_client(self) -> async_redis_client:  # pyright: ignore[reportUnknownParameterType]  # redis generics
        from redis.asyncio import RedisCluster

        from litellm import in_memory_llm_clients_cache

        client: Final = self.init_async_client()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # redis generics
        if not isinstance(client, RedisCluster):
            return client  # pyright: ignore[reportUnknownVariableType]  # redis generics
        cache_key: Final = f"{self._get_async_client_cache_key()}-pubsub"
        cached_client: Final = in_memory_llm_clients_cache.get_cache(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # untyped in-memory client cache
            key=cache_key
        )
        if cached_client is not None:
            return cast(  # cast-ok: per-loop pub/sub client stored by this method  # pyright: ignore[reportUnknownVariableType]  # redis generics
                async_redis_client, cached_client
            )
        pubsub_client: Final = _cluster_node_pubsub_client(  # pyright: ignore[reportUnknownVariableType]  # redis generics
            cluster=client
        )
        in_memory_llm_clients_cache.set_cache(key=cache_key, value=pubsub_client, litellm_owned_client=True)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # untyped in-memory client cache
        return pubsub_client  # pyright: ignore[reportUnknownVariableType]  # redis generics

    def _async_commands(self) -> _AsyncRedisCommands:
        return self.init_async_client()

    def _async_client_object(self) -> object:
        return self.init_async_client()

    def check_and_fix_namespace(self, key: str) -> str:
        """
        Make sure each key starts with the given namespace
        """
        if key is None:
            return key
        if self.namespace and not key.startswith(self.namespace + ":"):
            key = self.namespace + ":" + key

        return key

    def _parse_redis_major_version(self) -> int:
        """
        Parse Redis version to extract the major version number.

        Handles multiple version formats:
        - Strings: "7.0.0", "6", "7.0.0-rc1", " 7.0.0 "
        - Floats: 7.0 (e.g., from AWS ElastiCache Valkey)
        - Integers: 7
        - Malformed: "latest", "", "Unknown" (defaults to DEFAULT_REDIS_MAJOR_VERSION)

        Returns:
            int: The major version number (defaults to DEFAULT_REDIS_MAJOR_VERSION if unparseable)
        """
        if self.redis_version == "Unknown":
            return DEFAULT_REDIS_MAJOR_VERSION

        try:
            version_str: Final = str(self.redis_version).strip()
            # Handle cases where there's no dot (e.g., "7" or 7)
            if "." in version_str:
                major_version = int(version_str.split(".")[0])
            else:
                # Direct integer or single-digit string
                major_version = int(float(version_str))
            return major_version
        except (ValueError, AttributeError):
            # Fallback for unparseable versions (e.g., "v7.0.0", "latest")
            return DEFAULT_REDIS_MAJOR_VERSION

    def set_cache(self, key: str, value: object, **kwargs: object):
        ttl: Final = self.get_ttl(**kwargs)
        print_verbose(
            "Set Redis Cache: key: %s\nValue %s\nttl=%s, redis_version=%s",
            key,
            value,
            ttl,
            self.redis_version,
        )
        key = self.check_and_fix_namespace(key=key)
        try:
            start_time: Final = time.time()
            self.redis_client.set(name=key, value=str(value), ex=ttl)
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            self.service_logger_obj.service_success_hook(
                service=ServiceTypes.REDIS,
                duration=_duration,
                call_type="set_cache",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=end_time,
            )
        except Exception as e:
            # NON blocking - notify users Redis is throwing an exception
            print_verbose(f"litellm.caching.caching: set() - Got exception from REDIS : {e}")

    def increment_cache(self, key: str, value: int, ttl: float | None = None, **kwargs: object) -> int:
        _redis_client: Final = self.redis_client
        start_time = time.time()
        set_ttl: Final = self.get_ttl(ttl=ttl)
        key = self.check_and_fix_namespace(key=key)
        try:
            start_time = time.time()
            result: Final[int] = _redis_client.incr(name=key, amount=value)
            end_time = time.time()
            _duration = end_time - start_time
            self.service_logger_obj.service_success_hook(
                service=ServiceTypes.REDIS,
                duration=_duration,
                call_type="increment_cache",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=end_time,
            )

            if set_ttl is not None:
                # check if key already has ttl, if not -> set ttl
                start_time = time.time()
                current_ttl: Final = _redis_client.ttl(key)
                end_time = time.time()
                _duration = end_time - start_time
                self.service_logger_obj.service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="increment_cache_ttl",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                )
                if current_ttl == -1:
                    # Key has no expiration
                    start_time = time.time()
                    _redis_client.expire(key, set_ttl)
                    end_time = time.time()
                    _duration = end_time - start_time
                    self.service_logger_obj.service_success_hook(
                        service=ServiceTypes.REDIS,
                        duration=_duration,
                        call_type="increment_cache_expire",
                        caller=_get_call_stack_info(),
                        start_time=start_time,
                        end_time=end_time,
                    )
            return result
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            log_redis_failure(
                verbose_logger, logging.ERROR, "LiteLLM Redis Caching: increment_cache() - Got exception from REDIS", e
            )
            raise e

    @_redis_circuit_breaker_guard_sync
    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        """Add ``value`` to ``key``, clamp the result at zero, and give a new key ``ttl``, in one Lua call.

        A counter whose key expired while a request was still in flight would otherwise be
        recreated negative by that request's decrement. Clamping inside the same call is what
        keeps it safe: a separate corrective write could land after another pod's increment and
        erase it.

        The TTL is set only on a key that has none, so a counter expires ``ttl`` after it was
        created rather than ``ttl`` after it was last touched. Refreshing it on every touch
        would keep a count a dead worker never decremented alive for as long as the group
        takes traffic. Returns the resulting count.
        """
        namespaced_key: Final = self.check_and_fix_namespace(key=key)
        count: Final[object] = self.redis_client.eval(  # pyright: ignore[reportAttributeAccessIssue]  # stubs omit eval
            _INCREMENT_WITH_FLOOR_LUA, 1, namespaced_key, value, ttl
        )
        return _LUA_COUNT.validate_python(count)

    @_redis_circuit_breaker_guard_sync
    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        """Read integer counters for ``key_list``, in order, raising when Redis cannot answer.

        ``batch_get_cache`` swallows every failure and returns an empty dict, which the caller
        cannot tell apart from "every counter is unset". A caller that has to fall back to its
        own numbers when Redis is unreachable needs the failure, not a dict of zeros.
        """
        namespaced_keys: Final = [self.check_and_fix_namespace(key=key) for key in key_list]
        return _decoded_counts(self._run_redis_mget_operation(keys=namespaced_keys))

    @_redis_circuit_breaker_guard
    async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        """Async twin of ``batch_get_counts``, raising on failure the same way."""
        namespaced_keys: Final = [self.check_and_fix_namespace(key=key) for key in key_list]
        return _decoded_counts(await self._async_run_redis_mget_operation(keys=namespaced_keys))

    @_redis_circuit_breaker_guard
    async def async_scan_iter(self, pattern: str, count: int = 100) -> list:
        start_time: Final = time.time()
        try:
            keys: Final = []
            _redis_client: Final = self.init_async_client()
            if not hasattr(_redis_client, "scan_iter"):
                verbose_logger.debug(
                    "Redis client does not support scan_iter, potentially using Redis Cluster. Returning empty list."
                )
                return []

            pattern = self.check_and_fix_namespace(key=pattern)
            async for key in _redis_client.scan_iter(match=pattern + "*", count=count):
                keys.append(key)
                if len(keys) >= count:
                    break

            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_scan_iter",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                )
            )  # DO NOT SLOW DOWN CALL B/C OF THIS
            return keys
        except Exception as e:
            # NON blocking - notify users Redis is throwing an exception
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_scan_iter",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                )
            )
            raise e

    @_redis_circuit_breaker_guard_sync
    def run_sync_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        client: Final[object] = getattr(self, "redis_client", None)
        if not has_attributes(client, _SyncRedisEval, "eval"):
            raise NotImplementedError("Redis client does not support scripts")
        return client.eval(script, len(keys), *(self.check_and_fix_namespace(key) for key in keys), *args)

    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        """
        Register a Lua script with Redis asynchronously.
        Works with both standalone Redis and Redis Cluster.

        The returned callable namespaces every key it is invoked with, so Lua
        scripts hit the same prefixed keys as get/set/increment. Without this,
        scripts would operate on raw keys while the rest of the cache uses the
        namespace, leaving rate-limit and lock keys outside the configured prefix.

        Registration is deferred to call time and cached per running event loop
        (via in_memory_llm_clients_cache, which keys its entries on the loop). A
        registered script is bound to the connection of the loop it was created
        on; awaiting it from another loop raises "got Future attached to a
        different loop". Binding lazily on the calling loop gives the script the
        same per-loop scoping init_async_client already gives the clients, so a
        script registered once at startup is never reused across loops.

        Args:
            script (str): The Lua script to register

        Returns:
            A callable ``(keys, args, client=None)`` that runs the script
            against the calling loop's Redis client.
        """
        # Keyed by connection params and namespace as well as the script, so
        # two RedisCache instances pointing at different servers or using
        # different key prefixes never share an executor; in_memory_llm_clients_cache
        # then adds the running loop, completing the per-(client, namespace, loop)
        # scoping.
        script_cache_key: Final = (
            f"redis-registered-script-{self._get_async_client_cache_key()}-"
            f"{self.namespace}-{hashlib.sha256(script.encode()).hexdigest()[:16]}"
        )

        async def run_script(
            keys: Sequence[str],
            args: Sequence[str | bytes | int | float],
            client: object = None,
        ) -> object:
            async def execute() -> object:
                executor: Callable[..., Awaitable[object]] | None = litellm.in_memory_llm_clients_cache.get_cache(
                    key=script_cache_key
                )
                if executor is None:
                    executor = self._register_script_for_current_loop(script)
                    litellm.in_memory_llm_clients_cache.set_cache(key=script_cache_key, value=executor)
                return await executor(keys=keys, args=args, client=client)

            return await _run_under_circuit_breaker(self._health, "run_script", lambda: self._admit_async_call(execute))

        return run_script

    def _register_script_for_current_loop(self, script: str) -> Callable[..., Awaitable[object]]:
        """
        Register the script against the current event loop's Redis client.

        Kept separate from async_register_script so each loop caches its own
        executor; see that method for why the binding must be per loop.
        """
        _redis_client: Final = self._async_client_object()
        if has_attributes(_redis_client, _SupportsRegisterScript, "register_script"):
            registered_script: Final = _redis_client.register_script(script)

            async def standalone_executor(
                keys: Sequence[str],
                args: Sequence[str | bytes | int | float],
                client: object = None,
            ) -> object:
                namespaced_keys: Final = tuple(self.check_and_fix_namespace(key=key) for key in keys)
                return await registered_script(
                    keys=namespaced_keys,
                    args=args,
                    client=client if client is not None else self._async_client_object(),
                )

            return standalone_executor

        if has_attributes(_redis_client, _SupportsScriptLoad, "script_load"):
            script_sha: Final = _redis_client.script_load(script)

            async def cluster_executor(
                keys: Sequence[str],
                args: Sequence[str | bytes | int | float],
                client: object = None,
            ) -> object:
                namespaced_keys: Final = tuple(self.check_and_fix_namespace(key=key) for key in keys)
                return await _redis_client.evalsha(script_sha, len(namespaced_keys), *namespaced_keys, *args)

            return cluster_executor

        raise ValueError("Redis client does not support Lua script registration")

    @_redis_circuit_breaker_guard
    async def async_set_cache(self, key: str | None, value: object, **kwargs):
        from redis.asyncio import Redis

        if key is None:
            verbose_logger.debug(
                "LiteLLM Redis Caching: async set() skipped — key is None, value=%r",
                value,
            )
            return None

        start_time: Final = time.time()
        try:
            _redis_client: Final[Redis[bytes | str]] = self.init_async_client()
        except Exception as e:
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                    call_type="async_set_cache",
                    caller=_get_call_stack_info(),
                )
            )
            log_redis_failure(
                verbose_logger, logging.ERROR, "LiteLLM Redis Caching: async set() - Got exception from REDIS", e
            )
            raise e

        key = self.check_and_fix_namespace(key=key)
        ttl: Final = self.get_ttl(**kwargs)
        nx: Final = kwargs.get("nx", False)
        print_verbose("Set ASYNC Redis Cache: key: %s\nValue %s\nttl=%s", key, value, ttl)

        try:
            if not hasattr(_redis_client, "set"):
                raise Exception("Redis client cannot set cache. Attribute not found.")
            result: Final = await _redis_client.set(
                name=key,
                value=json.dumps(value),
                nx=nx,
                ex=ttl,
            )
            print_verbose("Successfully Set ASYNC Redis Cache: key: %s\nValue %s\nttl=%s", key, value, ttl)
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_set_cache",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
            return result
        except Exception as e:
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_set_cache",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
            log_redis_failure(
                verbose_logger, logging.ERROR, "LiteLLM Redis Caching: async set() - Got exception from REDIS", e
            )
            _record_swallowed_redis_failure(self._health, e)

    async def _pipeline_helper(
        self,
        pipe: pipeline | cluster_pipeline,
        cache_list: Sequence[tuple[str, object]],
        ttl: float | None,
    ) -> Sequence[object]:
        """
        Helper function for executing a pipeline of set operations on Redis
        """
        ttl = self.get_ttl(ttl=ttl)
        # Iterate through each key-value pair in the cache_list and set them in the pipeline.
        for cache_key, cache_value in cache_list:
            cache_key = self.check_and_fix_namespace(key=cache_key)
            print_verbose("Set ASYNC Redis Cache PIPELINE: key: %s\nValue %s\nttl=%s", cache_key, cache_value, ttl)
            json_cache_value = json.dumps(cache_value)
            # Set the value with a TTL if it's provided.
            _td: timedelta | None = None
            if ttl is not None:
                _td = timedelta(seconds=ttl)
            pipe.set(
                name=cache_key,
                value=json_cache_value,
                ex=_td,
            )
        # Execute the pipeline and return the results.
        results: Final = await pipe.execute()
        return results

    @_redis_circuit_breaker_guard
    async def async_set_cache_pipeline(
        self, cache_list: Sequence[tuple[str, object]], ttl: float | None = None, **kwargs: object
    ):
        """
        Use Redis Pipelines for bulk write operations
        """
        # don't waste a network request if there's nothing to set
        if len(cache_list) == 0:
            return

        _redis_client: Final = self.init_async_client()
        start_time: Final = time.time()

        print_verbose(
            "Set Async Redis Cache: key list: %s\nttl=%s, redis_version=%s",
            cache_list,
            ttl,
            self.redis_version,
        )
        try:
            async with _redis_client.pipeline(transaction=False) as pipe:
                results: Final = await self._pipeline_helper(pipe, cache_list, ttl)

            print_verbose(f"pipeline results: {results}")
            # Optionally, you could process 'results' to make sure that all set operations were successful.
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_set_cache_pipeline",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
            return
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_set_cache_pipeline",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )

            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async set_cache_pipeline() - Got exception from REDIS",
                e,
            )
            _record_swallowed_redis_failure(self._health, e)

    @_redis_circuit_breaker_guard
    async def async_set_cache_pipeline_with_ttls(self, cache_list: Sequence[tuple[str, object, float | None]]) -> None:
        """One round trip for writes whose TTLs differ; a ``None`` TTL falls back to the default TTL."""
        if len(cache_list) == 0:
            return
        commands: Final = tuple(
            (self.check_and_fix_namespace(key=cache_key), json.dumps(cache_value), self.get_ttl(ttl=ttl))
            for cache_key, cache_value, ttl in cache_list
        )
        start_time: Final = time.time()
        try:
            async with self.init_async_client().pipeline(transaction=False) as pipe:
                for cache_key, json_cache_value, ttl in commands:
                    pipe.set(name=cache_key, value=json_cache_value, ex=None if ttl is None else timedelta(seconds=ttl))
                await pipe.execute()
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    call_type="async_set_cache_pipeline_with_ttls",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=time.time(),
                )
            )
        except Exception as e:
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    error=e,
                    call_type="async_set_cache_pipeline_with_ttls",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=time.time(),
                )
            )
            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async_set_cache_pipeline_with_ttls() - Got exception from REDIS",
                e,
            )
            _record_swallowed_redis_failure(self._health, e)

    async def _set_cache_sadd_helper(
        self,
        redis_client: async_redis_client,
        key: str,
        value: Sequence[bytes | float | str],
        ttl: float | None,
    ) -> None:
        """Helper function for async_set_cache_sadd. Separated for testing."""
        ttl = self.get_ttl(ttl=ttl)
        try:
            await redis_client.sadd(key, *value)
            if ttl is not None:
                _td: Final = timedelta(seconds=ttl)
                await redis_client.expire(key, _td)
        except Exception:
            raise

    @_redis_circuit_breaker_guard
    async def async_set_cache_sadd(
        self, key: str, value: Sequence[bytes | float | str], ttl: float | None, **kwargs: object
    ):
        from redis.asyncio import Redis

        start_time: Final = time.time()
        try:
            _redis_client: Final[Redis[bytes | str]] = self.init_async_client()
        except Exception as e:
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                    call_type="async_set_cache_sadd",
                    caller=_get_call_stack_info(),
                )
            )
            # NON blocking - notify users Redis is throwing an exception
            log_redis_failure(
                verbose_logger, logging.ERROR, "LiteLLM Redis Caching: async set() - Got exception from REDIS", e
            )
            raise e

        key = self.check_and_fix_namespace(key=key)
        print_verbose("Set ASYNC Redis Cache: key: %s\nValue %s\nttl=%s", key, value, ttl)
        try:
            await self._set_cache_sadd_helper(redis_client=_redis_client, key=key, value=value, ttl=ttl)
            print_verbose("Successfully Set ASYNC Redis Cache SADD: key: %s\nValue %s\nttl=%s", key, value, ttl)
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_set_cache_sadd",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
        except Exception as e:
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_set_cache_sadd",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
            # NON blocking - notify users Redis is throwing an exception
            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async set_cache_sadd() - Got exception from REDIS",
                e,
            )
            _record_swallowed_redis_failure(self._health, e)

    @_redis_circuit_breaker_guard
    async def batch_cache_write(self, key: str, value: object, scoped_ttl: int | None = None, **kwargs: object):
        async with self._batch_flush_lock():
            with self._batch_buffer_lock:
                self.redis_batch_writing_buffer.append((key, value, scoped_ttl))
                should_flush: Final = (
                    scoped_ttl is not None or len(self.redis_batch_writing_buffer) >= self.redis_flush_size
                )
            if should_flush:
                await self._flush_cache_buffer()

    def _batch_flush_lock(self) -> asyncio.Lock:
        loop_token: Final = running_loop_token()
        with self._batch_buffer_lock:
            lock: Final = self._batch_flush_locks.get(loop_token)
            if lock is not None:
                return lock
            new_lock: Final = asyncio.Lock()
            self._batch_flush_locks[loop_token] = new_lock
            return new_lock

    @staticmethod
    async def _incrbyfloat_with_ttl(
        _redis_client: "Redis[bytes | str]", key: str, value: float, ttl: int | None, refresh_ttl: bool
    ) -> float:
        """INCRBYFLOAT plus its TTL command in one round trip; a third only when an unexpiring key needs an EXPIRE."""
        if ttl is None:
            return await _redis_client.incrbyfloat(name=key, amount=value)
        async with _redis_client.pipeline(transaction=False) as pipe:
            pipe.incrbyfloat(name=key, amount=value)
            if refresh_ttl:
                pipe.expire(key, ttl)
            else:
                pipe.ttl(key)
            result, ttl_or_expire = await pipe.execute()
        if not refresh_ttl and ttl_or_expire == -1:
            await _redis_client.expire(key, ttl)
        return float(result)

    @_redis_circuit_breaker_guard
    async def async_increment(
        self,
        key: str,
        value: float,
        ttl: int | None = None,
        parent_otel_span: Span | None = None,
        refresh_ttl: bool = False,
    ) -> float:
        from redis.asyncio import Redis

        _redis_client: Final[Redis[bytes | str]] = self.init_async_client()
        start_time: Final = time.time()
        _used_ttl: Final = self.get_ttl(ttl=ttl)
        key = self.check_and_fix_namespace(key=key)
        try:
            result: Final = await self._incrbyfloat_with_ttl(
                _redis_client, key=key, value=value, ttl=_used_ttl, refresh_ttl=refresh_ttl
            )

            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time

            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_increment",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=parent_otel_span,
                )
            )
            return result
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_increment",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=parent_otel_span,
                )
            )
            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async async_increment() - Got exception from REDIS",
                e,
            )
            raise e

    @_redis_circuit_breaker_guard
    async def async_set_max(
        self,
        key: str,
        value: float,
        ttl: int | None = None,
    ) -> float | None:
        """Atomically set ``key`` to ``value`` only when ``value`` is greater
        than the stored value (or the key is unset), refreshing the TTL.

        Monotonic by construction: it never lowers the stored value, so a repair
        that writes an authoritative-but-slightly-stale total cannot clobber a
        concurrent increment that has already pushed the counter higher. The
        GET/compare/SET runs in a single Lua call, so it is also atomic across
        racing callers and pods. Returns the resulting value.
        """
        _redis_client: Final = self.init_async_client()
        _used_ttl: Final = self.get_ttl(ttl=ttl)
        key = self.check_and_fix_namespace(key=key)
        lua: Final = (
            "local cur = redis.call('GET', KEYS[1]) "
            "if cur == false or tonumber(cur) < tonumber(ARGV[1]) then "
            "redis.call('SET', KEYS[1], ARGV[1]) "
            "if tonumber(ARGV[2]) > 0 then redis.call('EXPIRE', KEYS[1], ARGV[2]) end "
            "return ARGV[1] end "
            "return cur"
        )
        result = cast(
            "str | bytes | int | float | None",
            await _redis_client.eval(lua, 1, key, str(value), str(int(_used_ttl or 0))),
        )
        if result is None:
            return None
        if isinstance(result, bytes):
            result = result.decode()
        return float(result)

    @_redis_circuit_breaker_guard
    async def async_increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        """Async twin of ``increment_with_floor``, sharing its Lua script and its guarantees."""
        _redis_client: Final = self._async_commands()
        namespaced_key: Final = self.check_and_fix_namespace(key=key)
        count: Final = await _redis_client.eval(_INCREMENT_WITH_FLOOR_LUA, 1, namespaced_key, value, ttl)
        return _LUA_COUNT.validate_python(count)

    @_redis_circuit_breaker_guard
    async def async_increment_if_present(
        self, key: str, value: float, parent_otel_span: Span | None = None
    ) -> float | None:
        _redis_client: Final = self._async_commands()
        namespaced_key: Final = self.check_and_fix_namespace(key=key)
        start_time: Final = time.time()
        try:
            total: Final = _LUA_OPTIONAL_TOTAL.validate_python(
                await _redis_client.eval(_INCREMENT_IF_PRESENT_LUA, 1, namespaced_key, value)
            )
        except Exception as e:
            failed_at: Final = time.time()
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=failed_at - start_time,
                    error=e,
                    call_type="async_increment_if_present",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=failed_at,
                    parent_otel_span=parent_otel_span,
                )
            )
            raise
        end_time: Final = time.time()
        asyncio.create_task(
            self.service_logger_obj.async_service_success_hook(
                service=ServiceTypes.REDIS,
                duration=end_time - start_time,
                call_type="async_increment_if_present",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=end_time,
                parent_otel_span=parent_otel_span,
            )
        )
        return total

    async def _flush_cache_buffer(self) -> None:
        with self._batch_buffer_lock:
            entries: Final = tuple(self.redis_batch_writing_buffer)
            self.redis_batch_writing_buffer.clear()
        print_verbose(f"flushing to redis....reached size of buffer {len(entries)}")
        try:
            with background_job_span("redis_cache_flush"):
                if any(ttl is not None for _, _, ttl in entries):
                    await self.async_set_cache_pipeline_with_ttls(entries)
                else:
                    await self.async_set_cache_pipeline(tuple((key, value) for key, value, _ in entries))
        except BaseException:
            with self._batch_buffer_lock:
                self.redis_batch_writing_buffer.extendleft(reversed(entries))
            raise

    def _get_cache_logic(self, cached_response: bytes | str | None):
        """
        Common 'get_cache_logic' across sync + async redis client implementations
        """
        if cached_response is None:
            return None
        decoded: Final = cached_response.decode("utf-8") if isinstance(cached_response, bytes) else cached_response
        try:
            return json.loads(decoded)
        except Exception:
            return ast.literal_eval(decoded)

    @_redis_circuit_breaker_guard_sync
    def get_cache(self, key: str, parent_otel_span: Span | None = None, **kwargs: object):
        try:
            key = self.check_and_fix_namespace(key=key)
            print_verbose(f"Get Redis Cache: key: {key}")
            start_time: Final = time.time()
            cached_response: Final = self.redis_client.get(key)
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            self.service_logger_obj.service_success_hook(
                service=ServiceTypes.REDIS,
                duration=_duration,
                call_type="get_cache",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=end_time,
                parent_otel_span=parent_otel_span,
            )
            print_verbose("Got Redis Cache: key: %s, cached_response %s", key, cached_response)
            return self._get_cache_logic(cached_response=cached_response)
        except Exception as e:
            log_redis_failure(
                verbose_logger, logging.ERROR, "litellm.caching.caching: get() - Got exception from REDIS", e
            )
            _record_swallowed_redis_failure(self._health, e)

    def _run_redis_mget_operation(self, keys: list[str]) -> Sequence[bytes | str | None]:
        """
        Wrapper to call `mget` on the redis client

        We use a wrapper so RedisCluster can override this method
        """
        return self.redis_client.mget(keys=keys)

    async def _async_run_redis_mget_operation(self, keys: list[str]) -> Sequence[bytes | str | None]:
        """
        Wrapper to call `mget` on the redis client

        We use a wrapper so RedisCluster can override this method
        """
        async_redis_client: Final = self.init_async_client()
        return await async_redis_client.mget(keys=keys)

    def batch_get_cache(
        self,
        key_list: list[str] | list[str | None],
        parent_otel_span: Span | None = None,
    ) -> dict:
        """
        Use Redis for bulk read operations

        Args:
            key_list: List of keys to get from Redis
            parent_otel_span: Optional parent OpenTelemetry span

        Returns:
            dict: A dictionary mapping keys to their cached values
        """
        key_value_dict = {}
        _key_list: Final = [key for key in key_list if key is not None]
        start_time: Final = time.time()
        admission: Final = _enter_circuit_breaker(self._health, "batch_get_cache")

        try:
            _keys: Final = [self.check_and_fix_namespace(key=cache_key or "") for cache_key in _key_list]
            results: Final = self._run_redis_mget_operation(keys=_keys)
            _exit_circuit_breaker(admission)
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            self.service_logger_obj.service_success_hook(
                service=ServiceTypes.REDIS,
                duration=_duration,
                call_type="batch_get_cache",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=end_time,
                parent_otel_span=parent_otel_span,
            )

            # Associate the results back with their keys.
            # 'results' is a list of values corresponding to the order of keys in '_key_list'.
            key_value_dict = dict(zip(_key_list, results))

            decoded_results: Final[dict[str, object]] = {}
            for k, v in key_value_dict.items():
                if isinstance(k, bytes):
                    k = k.decode("utf-8")
                v = self._get_cache_logic(v)
                decoded_results[k] = v

            return decoded_results
        except Exception as e:
            failed_at: Final = time.time()
            self.service_logger_obj.service_failure_hook(
                service=ServiceTypes.REDIS,
                duration=failed_at - start_time,
                error=e,
                call_type="batch_get_cache",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=failed_at,
                parent_otel_span=parent_otel_span,
            )
            log_redis_failure(verbose_logger, logging.ERROR, "Error occurred in batch get cache", e)
            _record_swallowed_redis_failure(self._health, e)
            return key_value_dict

    @_redis_circuit_breaker_guard
    async def async_getrange(self, key: str, start: int, end: int) -> str:
        return await self._getrange(key, start, end)

    async def async_getrange_without_tripping_breaker(self, key: str, start: int, end: int) -> str:
        return await _run_without_tripping_breaker(
            self._health,
            "async_getrange_without_tripping_breaker",
            lambda: self._admit_async_call(lambda: self._getrange(key, start, end)),
        )

    async def _getrange(self, key: str, start: int, end: int) -> str:
        value: Final = _GETRANGE_REPLY.validate_python(
            await self._async_commands().getrange(self.check_and_fix_namespace(key=key), start, end)
        )
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value

    @_redis_circuit_breaker_guard
    async def async_set_existing_returning_previous(self, key: str, value: str, ttl: int | None) -> str | None:
        previous: Final = _SET_GET_REPLY.validate_python(
            await _set_existing_reply(self._async_commands(), self.check_and_fix_namespace(key=key), value, ttl)
        )
        return previous.decode("utf-8", errors="replace") if isinstance(previous, bytes) else previous

    @_redis_circuit_breaker_guard
    async def async_get_cache(
        self, key: str, parent_otel_span: Span | None = None, *, raise_on_error: bool = False, **kwargs: object
    ):
        from redis.asyncio import Redis

        _redis_client: Final[Redis[bytes | str]] = self.init_async_client()
        key = self.check_and_fix_namespace(key=key)
        start_time: Final = time.time()

        try:
            print_verbose(f"Get Async Redis Cache: key: {key}")
            cached_response: Final = await _redis_client.get(key)
            print_verbose("Got Async Redis Cache: key: %s, cached_response %s", key, cached_response)
            response: Final = self._get_cache_logic(cached_response=cached_response)

            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_get_cache",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=parent_otel_span,
                )
            )
            return response
        except Exception as e:
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_get_cache",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=parent_otel_span,
                )
            )
            print_verbose(f"litellm.caching.caching: async get() - Got exception from REDIS: {e}")
            if raise_on_error:
                raise
            _record_swallowed_redis_failure(self._health, e)

    @_redis_circuit_breaker_guard
    async def async_batch_get_cache(
        self,
        key_list: list[str] | list[str | None],
        parent_otel_span: Span | None = None,
    ) -> dict:
        """
        Use Redis for bulk read operations

        Args:
            key_list: List of keys to get from Redis
            parent_otel_span: Optional parent OpenTelemetry span

        Returns:
            dict: A dictionary mapping keys to their cached values

        `.mget` does not support None keys. This will filter out None keys.
        """
        # typed as Any, redis python lib has incomplete type stubs for RedisCluster and does not include `mget`
        key_value_dict = {}
        start_time: Final = time.time()
        _key_list: Final = [key for key in key_list if key is not None]
        try:
            _keys: Final[list[str]] = []
            for cache_key in _key_list:
                cache_key = self.check_and_fix_namespace(key=cache_key)
                _keys.append(cache_key)
            results: Final = await self._async_run_redis_mget_operation(keys=_keys)
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_batch_get_cache",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=parent_otel_span,
                )
            )

            # Associate the results back with their keys.
            # 'results' is a list of values corresponding to the order of keys in 'key_list'.
            key_value_dict = dict(zip(_key_list, results))

            decoded_results: Final[dict[str, object]] = {}
            for k, v in key_value_dict.items():
                if isinstance(k, bytes):
                    k = k.decode("utf-8")
                v = self._get_cache_logic(v)
                decoded_results[k] = v

            return decoded_results
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_batch_get_cache",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=parent_otel_span,
                )
            )
            log_redis_failure(verbose_logger, logging.ERROR, "Error occurred in async batch get cache", e)
            _record_swallowed_redis_failure(self._health, e)
            return key_value_dict

    def sync_ping(self) -> bool:
        """
        Tests if the sync redis client is correctly setup.
        """
        print_verbose("Pinging Sync Redis Cache")
        start_time: Final = time.time()
        try:
            response: Final[bool] = self.redis_client.ping()
            print_verbose(f"Redis Cache PING: {response}")
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            self.service_logger_obj.service_success_hook(
                service=ServiceTypes.REDIS,
                duration=_duration,
                call_type="sync_ping",
                caller=_get_call_stack_info(),
                start_time=start_time,
                end_time=end_time,
            )
            return response
        except Exception as e:
            # NON blocking - notify users Redis is throwing an exception
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            self.service_logger_obj.service_failure_hook(
                service=ServiceTypes.REDIS,
                duration=_duration,
                error=e,
                call_type="sync_ping",
                caller=_get_call_stack_info(),
            )
            verbose_logger.error("LiteLLM Redis Cache PING: - Got exception from REDIS : %s", e)
            raise e

    async def ping(self) -> bool:
        _redis_client: Final = self._async_commands()
        start_time: Final = time.time()
        print_verbose("Pinging Async Redis Cache")
        try:
            response: Final = await _redis_client.ping()
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_ping",
                    caller=_get_call_stack_info(),
                )
            )
            return response
        except Exception as e:
            # NON blocking - notify users Redis is throwing an exception
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_ping",
                    caller=_get_call_stack_info(),
                )
            )
            verbose_logger.error("LiteLLM Redis Cache PING: - Got exception from REDIS : %s", e)
            raise e

    @_redis_circuit_breaker_guard
    async def delete_cache_keys(self, keys: Iterable[str]):
        _redis_client: Final = self._async_commands()
        keys = [self.check_and_fix_namespace(key=key) for key in keys]
        # keys is a list, unpack it so it gets passed as individual elements to delete
        await _redis_client.delete(*keys)

    def client_list(self) -> list:
        client_list: Final[list] = self.redis_client.client_list()
        return client_list

    def info(self):
        info: Final = self.redis_client.info()
        return info

    def flush_cache(self):
        self.redis_client.flushall()

    def flushall(self):
        self.redis_client.flushall()

    async def disconnect(self):
        from litellm import in_memory_llm_clients_cache

        if self.async_redis_conn_pool is not None:
            await self.async_redis_conn_pool.disconnect(inuse_connections=True)
        cached_pubsub_client: Final = cast(  # cast-ok: only this module stores clients under this key  # pyright: ignore[reportUnknownVariableType]  # redis generics
            async_redis_client | None,
            in_memory_llm_clients_cache.get_cache(  # pyright: ignore[reportUnknownMemberType]  # untyped in-memory client cache
                key=f"{self._get_async_client_cache_key()}-pubsub"
            ),
        )
        if cached_pubsub_client is not None:
            try:
                await cached_pubsub_client.aclose()  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # redis stubs leave aclose unknown
            except Exception as e:  # noqa: BLE001  # best-effort close of a possibly-broken connection
                verbose_logger.debug("Error closing cached pub/sub Redis client: %s", e)
        try:
            self.redis_client.close()
        except Exception as e:
            verbose_logger.debug("Error closing sync Redis client: %s", e)

    async def test_connection(self) -> dict[str, str]:
        """
        Test the Redis connection by creating a new client and pinging it.

        This creates a fresh connection without using cached clients or connection pools
        to ensure the credentials are actually valid.

        Returns:
            dict: {"status": "success" | "failed", "message": str, "error": Optional[str]}
        """
        try:
            from .._redis import get_redis_async_client

            # Create a fresh Redis client with current settings
            redis_client: Final = get_redis_async_client(**self.redis_kwargs)

            # Test the connection
            ping_result: Final = await redis_client.ping()

            # Close the connection
            await redis_client.aclose()

            if ping_result:
                return {
                    "status": "success",
                    "message": "Redis connection test successful",
                }
            else:
                return {"status": "failed", "message": "Redis ping returned False"}
        except Exception as e:
            verbose_logger.error("Redis connection test failed: %s", e)
            return {
                "status": "failed",
                "message": f"Redis connection failed: {e}",
                "error": str(e),
            }

    @_redis_circuit_breaker_guard
    async def async_delete_cache(self, key: str):
        _redis_client: Final = self._async_commands()
        key = self.check_and_fix_namespace(key=key)
        # keys is str
        return await _redis_client.delete(key)

    def delete_cache(self, key: str):
        key = self.check_and_fix_namespace(key=key)
        self.redis_client.delete(key)

    async def _pipeline_increment_helper(
        self,
        pipe: pipeline,
        increment_list: list[RedisPipelineIncrementOperation],
    ) -> list[float] | None:
        """Helper function for pipeline increment operations"""
        # Iterate through each increment operation and add commands to pipeline
        for increment_op in increment_list:
            cache_key = self.check_and_fix_namespace(key=increment_op["key"])
            print_verbose(
                f"Increment ASYNC Redis Cache PIPELINE: key: {cache_key}\nValue {increment_op['increment_value']}\nttl={increment_op['ttl']}"
            )
            pipe.incrbyfloat(cache_key, increment_op["increment_value"])
            if increment_op["ttl"] is not None:
                _td = timedelta(seconds=increment_op["ttl"])
                pipe.expire(cache_key, _td)
        # Execute the pipeline and return results
        results: Final = await pipe.execute()
        # only return float values
        verbose_logger.debug("Increment ASYNC Redis Cache PIPELINE: results: %s", results)
        return [r for r in results if isinstance(r, float)]

    @_redis_circuit_breaker_guard
    async def async_increment_pipeline(
        self, increment_list: list[RedisPipelineIncrementOperation], **kwargs: object
    ) -> list[float] | None:
        """
        Use Redis Pipelines for bulk increment operations
        Args:
            increment_list: List of RedisPipelineIncrementOperation dicts containing:
                - key: str
                - increment_value: float
                - ttl_seconds: int
        """
        # don't waste a network request if there's nothing to increment
        if len(increment_list) == 0:
            return None

        from redis.asyncio import Redis

        _redis_client: Final[Redis[bytes | str]] = self.init_async_client()
        start_time: Final = time.time()

        print_verbose("Increment Async Redis Cache Pipeline: increment list: %s", increment_list)

        try:
            async with _redis_client.pipeline(transaction=False) as pipe:
                results: Final = await self._pipeline_increment_helper(pipe, increment_list)

            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_increment_pipeline",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
            return results
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_increment_pipeline",
                    caller=_get_call_stack_info(),
                    start_time=start_time,
                    end_time=end_time,
                    parent_otel_span=get_parent_otel_span_from_kwargs(kwargs),
                )
            )
            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async increment_pipeline() - Got exception from REDIS",
                e,
            )
            raise e

    @_redis_circuit_breaker_guard
    async def async_get_ttl(self, key: str) -> int | None:
        """
        Get the remaining TTL of a key in Redis

        Args:
            key (str): The key to get TTL for

        Returns:
            Optional[int]: The remaining TTL in seconds, or None if key doesn't exist

        Redis ref: https://redis.io/docs/latest/commands/ttl/
        """
        try:
            _redis_client: Final = self._async_commands()
            key = self.check_and_fix_namespace(key=key)
            ttl: Final = await _redis_client.ttl(key)
            if ttl <= -1:  # -1 means the key does not exist, -2 key does not exist
                return None
            return ttl
        except Exception as e:
            verbose_logger.debug("Redis TTL Error: %s", e)
            _record_swallowed_redis_failure(self._health, e)
            return None

    @_redis_circuit_breaker_guard
    async def async_refresh_ttl(self, key: str, ttl: int | None = None) -> bool:
        """EXPIRE an existing key without touching its value. False when the key is absent."""
        _used_ttl: Final = self.get_ttl(ttl=ttl)
        if _used_ttl is None:
            return False
        return await self._async_commands().expire(self.check_and_fix_namespace(key=key), _used_ttl)

    @_redis_circuit_breaker_guard
    async def async_rpush(
        self,
        key: str,
        values: Sequence[str | bytes | int | float],
        parent_otel_span: Span | None = None,
        **kwargs: object,
    ) -> int:
        """
        Append one or multiple values to a list stored at key

        Args:
            key: The Redis key of the list
            values: One or more values to append to the list
            parent_otel_span: Optional parent OpenTelemetry span

        Returns:
            int: The length of the list after the push operation
        """
        _redis_client: Final = self._async_commands()
        key = self.check_and_fix_namespace(key=key)
        start_time: Final = time.time()
        try:
            response: Final = await _redis_client.rpush(key, *values)
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_rpush",
                    caller=_get_call_stack_info(),
                )
            )
            return response
        except Exception as e:
            # NON blocking - notify users Redis is throwing an exception
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_rpush",
                    caller=_get_call_stack_info(),
                )
            )
            log_redis_failure(verbose_logger, logging.ERROR, "LiteLLM Redis Cache RPUSH: - Got exception from REDIS", e)
            raise e

    @_redis_circuit_breaker_guard
    async def async_rpush_and_trim(
        self,
        key: str,
        values: Sequence[str | bytes | int | float],
        max_len: int,
        ttl: int | None = None,
    ) -> int:
        """Append values, keep only the newest ``max_len`` entries, and refresh ``ttl`` in one MULTI/EXEC.

        Returns the list length right after the push, so callers can tell how many
        of the oldest entries the trim dropped.
        """
        _redis_client: Final = self._async_commands()
        namespaced_key: Final = self.check_and_fix_namespace(key=key)
        start_time: Final = time.time()
        try:
            async with _transaction_or_cluster_pipeline(_redis_client) as pipe:
                pipe.rpush(namespaced_key, *values)
                if max_len > 0:
                    pipe.ltrim(namespaced_key, -max_len, -1)
                if ttl is not None and ttl > 0:
                    pipe.expire(namespaced_key, ttl)
                results: Final = await pipe.execute()
            for r in results:
                if isinstance(r, Exception):
                    raise r
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    call_type="async_rpush_and_trim",
                    caller=_get_call_stack_info(),
                )
            )
            return int(results[0])
        except Exception as e:
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    error=e,
                    call_type="async_rpush_and_trim",
                    caller=_get_call_stack_info(),
                )
            )
            log_redis_failure(
                verbose_logger, logging.ERROR, "LiteLLM Redis Cache RPUSH+LTRIM: - Got exception from REDIS", e
            )
            raise e

    async def _pipeline_rpush_helper(
        self,
        pipe: pipeline,
        rpush_list: Sequence[RedisPipelineRpushOperation],
    ) -> list[int]:
        """Helper function for pipeline rpush operations"""
        rpush_indices: Final[list[int]] = []  # mutable-ok: local accumulator tracking RPUSH result offsets
        cmd_index = 0  # rebind-ok: tracks cumulative command count queued on the pipeline
        for rpush_op in rpush_list:
            key = self.check_and_fix_namespace(key=rpush_op["key"])
            pipe.rpush(key, *rpush_op["values"])
            rpush_indices.append(cmd_index)
            cmd_index += 1
            max_len = rpush_op.get("max_len")
            if max_len is not None and max_len > 0:
                pipe.ltrim(key, -max_len, -1)
                cmd_index += 1
            ttl = rpush_op.get("ttl")
            if ttl is not None and ttl > 0:
                pipe.expire(key, ttl)
                cmd_index += 1
        results: Final[Sequence[object]] = await pipe.execute()
        for r in results:
            if isinstance(r, Exception):
                raise r
        return [
            int(val) if isinstance(val, (int, float, str, bytes)) else 0 for val in (results[i] for i in rpush_indices)
        ]

    @_redis_circuit_breaker_guard
    async def async_llen(self, key: str) -> int:
        _redis_client: Final = self._async_commands()
        namespaced_key: Final = self.check_and_fix_namespace(key=key)
        start_time: Final = time.time()
        try:
            length: Final = int(await _redis_client.llen(namespaced_key))
        except Exception as e:
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # untyped hook kwargs
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    error=e,
                    call_type="async_llen",
                    caller=_get_call_stack_info(),
                )
            )
            raise
        else:
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(  # pyright: ignore[reportUnknownMemberType]  # untyped hook kwargs
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    call_type="async_llen",
                    caller=_get_call_stack_info(),
                )
            )
            return length

    @_redis_circuit_breaker_guard
    async def async_llen_pipeline(self, keys: Sequence[str]) -> tuple[int, ...]:
        if not keys:
            return ()
        _redis_client: Final = self._async_commands()
        start_time: Final = time.time()
        try:
            async with _redis_client.pipeline(transaction=False) as pipe:
                for key in keys:
                    pipe.llen(self.check_and_fix_namespace(key=key))
                results: Final = _PIPELINE_REPLIES.validate_python(
                    await pipe.execute()  # pyright: ignore[reportUnknownMemberType]  # redis pipeline execute is untyped
                )
            for r in results:
                if isinstance(r, Exception):
                    raise r
        except Exception as e:
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # untyped hook kwargs
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    error=e,
                    call_type="async_llen_pipeline",
                    caller=_get_call_stack_info(),
                )
            )
            raise
        else:
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(  # pyright: ignore[reportUnknownMemberType]  # untyped hook kwargs
                    service=ServiceTypes.REDIS,
                    duration=time.time() - start_time,
                    call_type="async_llen_pipeline",
                    caller=_get_call_stack_info(),
                )
            )
            return tuple(int(val) if isinstance(val, (int, float, str, bytes)) else 0 for val in results)

    @_redis_circuit_breaker_guard
    async def async_rpush_pipeline(
        self,
        rpush_list: Sequence[RedisPipelineRpushOperation],
    ) -> list[int]:
        """
        Use Redis Pipelines for bulk RPUSH operations

        Args:
            rpush_list: List of RedisPipelineRpushOperation dicts containing:
                - key: str
                - values: List[Any]

        Returns:
            List[int]: List lengths after each push
        """
        if len(rpush_list) == 0:
            return []

        _redis_client: Final = self._async_commands()
        start_time: Final = time.time()

        try:
            async with _redis_client.pipeline(transaction=False) as pipe:
                results: Final = await self._pipeline_rpush_helper(pipe, rpush_list)

            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_rpush_pipeline",
                    caller=_get_call_stack_info(),
                )
            )
            return results
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_rpush_pipeline",
                    caller=_get_call_stack_info(),
                )
            )
            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async_rpush_pipeline() - Got exception from REDIS",
                e,
            )
            raise e

    async def handle_lpop_count_for_older_redis_versions(self, pipe: pipeline, key: str, count: int) -> list[bytes]:
        result: Final[list[bytes]] = []
        for _ in range(count):
            pipe.lpop(key)
            results = await pipe.execute()

            # Filter out None values and decode bytes
            for r in results:
                if r is not None:
                    result.append(r)

        return result

    @_redis_circuit_breaker_guard
    async def async_lpop(
        self,
        key: str,
        count: int | None = None,
        parent_otel_span: Span | None = None,
        **kwargs: object,
    ) -> object:
        _redis_client: Final = self._async_commands()
        key = self.check_and_fix_namespace(key=key)
        start_time: Final = time.time()
        print_verbose(f"LPOP from Redis list: key: {key}, count: {count}")
        try:
            major_version: Final = self._parse_redis_major_version()

            if count is not None and major_version < 7:
                # For Redis < 7.0, use pipeline to execute multiple LPOP commands
                async with _redis_client.pipeline(transaction=False) as pipe:
                    result = await self.handle_lpop_count_for_older_redis_versions(pipe, key, count)
            else:
                # For Redis >= 7.0 or when count is None, use native LPOP with count
                result = await _redis_client.lpop(key, count)

            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_lpop",
                    caller=_get_call_stack_info(),
                )
            )

            # Handle result parsing if needed
            byte_items: Final = _bytes_items(result)
            if isinstance(result, bytes):
                try:
                    return result.decode("utf-8")
                except Exception:
                    return result
            elif byte_items is not None:
                try:
                    return [item.decode("utf-8") for item in byte_items]
                except Exception:
                    return result
            return result
        except Exception as e:
            # NON blocking - notify users Redis is throwing an exception
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_lpop",
                    caller=_get_call_stack_info(),
                )
            )
            log_redis_failure(verbose_logger, logging.ERROR, "LiteLLM Redis Cache LPOP: - Got exception from REDIS", e)
            raise e

    async def _pipeline_lpop_helper(
        self,
        pipe: pipeline,
        lpop_list: list[RedisPipelineLpopOperation],
    ) -> list[list[str] | None]:
        """Helper function for pipeline lpop operations.

        For Redis >= 7, queues one LPOP(key, count) per operation.
        For Redis < 7, queues `count` individual LPOP(key) commands per operation.
        """
        major_version: Final = self._parse_redis_major_version()

        if major_version >= 7:
            for lpop_op in lpop_list:
                key = self.check_and_fix_namespace(key=lpop_op["key"])
                pipe.lpop(key, lpop_op["count"])
            raw_results = await pipe.execute()
        else:
            # For Redis < 7, LPOP doesn't support count param.
            # Issue `count` individual LPOP commands per key, all in one pipeline.
            counts: Final[list[int]] = []
            for lpop_op in lpop_list:
                key = self.check_and_fix_namespace(key=lpop_op["key"])
                count = lpop_op["count"] or 1
                counts.append(count)
                for _ in range(count):
                    pipe.lpop(key)
            flat_results: Final = await pipe.execute()

            # Re-group the flat results back into per-key lists
            raw_results = []
            offset = 0
            for count in counts:
                key_results = [r for r in flat_results[offset : offset + count] if r is not None]
                raw_results.append(key_results if key_results else None)
                offset += count

        # Raise on per-command errors (matches _pipeline_rpush_helper behavior)
        for r in raw_results:
            if isinstance(r, Exception):
                raise r

        # Decode bytes -> str for each result set
        decoded_results: Final[list[list[str] | None]] = []
        for r in raw_results:
            if r is None:
                decoded_results.append(None)
            elif isinstance(r, list):
                try:
                    decoded_results.append(
                        [item.decode("utf-8") if isinstance(item, bytes) else item for item in r if item is not None]
                        or None
                    )
                except Exception:
                    decoded_results.append(r)
            else:
                decoded_results.append(None)
        return decoded_results

    @_redis_circuit_breaker_guard
    async def async_lpop_pipeline(
        self,
        lpop_list: list[RedisPipelineLpopOperation],
    ) -> list[list[str] | None]:
        """
        Use Redis Pipelines for bulk LPOP operations

        Args:
            lpop_list: List of RedisPipelineLpopOperation dicts containing:
                - key: str
                - count: Optional[int]

        Returns:
            List[Optional[List[str]]]: Decoded results per key, None if key was empty
        """
        if len(lpop_list) == 0:
            return []

        _redis_client: Final = self._async_commands()
        start_time: Final = time.time()

        try:
            async with _redis_client.pipeline(transaction=False) as pipe:
                results: Final = await self._pipeline_lpop_helper(pipe, lpop_list)

            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_success_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    call_type="async_lpop_pipeline",
                    caller=_get_call_stack_info(),
                )
            )
            return results
        except Exception as e:
            ## LOGGING ##
            end_time = time.time()
            _duration = end_time - start_time
            asyncio.create_task(
                self.service_logger_obj.async_service_failure_hook(
                    service=ServiceTypes.REDIS,
                    duration=_duration,
                    error=e,
                    call_type="async_lpop_pipeline",
                    caller=_get_call_stack_info(),
                )
            )
            log_redis_failure(
                verbose_logger,
                logging.ERROR,
                "LiteLLM Redis Caching: async_lpop_pipeline() - Got exception from REDIS",
                e,
            )
            raise e
