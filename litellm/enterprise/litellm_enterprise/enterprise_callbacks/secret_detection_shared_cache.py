"""Clean-scan digests that Hide Secrets shares across workers and pods through Redis.

Redis holds one key per text that scanned clean, named by the sha256 digest of that text, so it never holds a text
or a secret. Each key also carries a fingerprint of everything that decides a scan's verdict (the litellm and
detect-secrets versions, the resolved detect-secrets config, and each plugin file's contents), so a worker never
trusts a verdict reached under other detectors.
"""

import asyncio
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Final, Protocol

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm._redis import resolve_secret_references
from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_cluster_cache import RedisClusterCache
from litellm.types.proxy.guardrails.guardrail_hooks.hide_secrets import HideSecretsCleanScanCache

_KEY_PREFIX: Final = "litellm:hide_secrets:clean"

_SERVICE_TARGET: Final = "hide_secrets_clean_scans"

_PLUGIN_PATHS: Final = TypeAdapter(tuple[Mapping[str, JsonValue], ...])

_STARTUP_NODES: Final[TypeAdapter[tuple[object, ...] | None]] = TypeAdapter(tuple[object, ...] | None)

# Settings RedisCache names as its own parameters; every other setting goes to the Redis client.
_NAMED_SETTINGS: Final = frozenset({"host", "port", "password", "socket_timeout", "startup_nodes", "ttl_seconds"})


class CleanScanStore(Protocol):
    async def async_batch_get_cache(
        self,
        key_list: list[str],  # mutable-ok: RedisCache.async_batch_get_cache takes a list
    ) -> Mapping[str, object]: ...

    async def async_set_cache_pipeline(
        self, cache_list: Sequence[tuple[str, object]], ttl: float | None = None
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class SharedCleanScans:
    store: CleanScanStore
    ttl_seconds: int
    writes: set[asyncio.Task[None]]  # mutable-ok: holds each fire-and-forget write until it finishes

    @with_service_target(_SERVICE_TARGET)
    async def clean(self, key_prefix: str, digests: Sequence[bytes]) -> frozenset[bytes]:
        """The digests another worker already scanned clean. A Redis error reads as no hits, so the text is scanned."""
        if not digests:
            return frozenset()
        keys: Final = tuple(f"{key_prefix}:{digest.hex()}" for digest in digests)
        try:
            found: Final = await self.store.async_batch_get_cache(list(keys))
        except Exception as error:  # noqa: BLE001  # an unreachable or tripped Redis must leave the text to be scanned
            verbose_proxy_logger.warning("Hide secrets could not read shared clean scans, so it scans: %s", error)
            return frozenset()
        return frozenset(digest for digest, key in zip(digests, keys) if found.get(key) is not None)

    def share(self, key_prefix: str, digests: Iterable[bytes]) -> None:
        """Write the digests without holding up the request; RedisCache logs and drops a failed write."""
        entries: Final = tuple((f"{key_prefix}:{digest.hex()}", 1) for digest in digests)
        if not entries:
            return
        write: Final = asyncio.ensure_future(self._write(entries))
        self.writes.add(write)  # rebind-ok: keeps the task alive until it finishes
        write.add_done_callback(self.writes.discard)

    @with_service_target(_SERVICE_TARGET)
    async def _write(self, entries: Sequence[tuple[str, object]]) -> None:
        try:
            await self.store.async_set_cache_pipeline(entries, ttl=self.ttl_seconds)
        except Exception as error:  # noqa: BLE001  # a failed write only costs another worker a scan
            verbose_proxy_logger.warning("Hide secrets could not share clean scans: %s", error)


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _file_digest(path: str) -> str:
    try:
        with open(path.removeprefix("file://"), "rb") as plugin_file:
            return hashlib.sha256(plugin_file.read()).hexdigest()
    except (OSError, ValueError):
        return "unreadable"


def _plugin_paths(plugins_used: object) -> tuple[str, ...]:
    try:
        plugins: Final = _PLUGIN_PATHS.validate_python(plugins_used)
    except ValidationError:
        return ()
    return tuple(path for plugin in plugins if isinstance(path := plugin.get("path"), str))


def clean_scan_key_prefix(detect_secrets_config: Mapping[str, object]) -> str:
    """The Redis key prefix for clean scans under this config, a digest of everything that decides a verdict."""
    inputs: Final = {
        "litellm": _package_version("litellm"),
        "detect-secrets": _package_version("detect-secrets"),
        "config": detect_secrets_config,
        "plugin_files": sorted(map(_file_digest, _plugin_paths(detect_secrets_config.get("plugins_used", ())))),
    }
    fingerprint: Final = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()
    return f"{_KEY_PREFIX}:{fingerprint[:32]}"


def build_shared_clean_scans(settings: HideSecretsCleanScanCache) -> SharedCleanScans:
    connection: Final = resolve_secret_references(settings.model_dump(exclude_none=True), kept_references=frozenset())
    startup_nodes: Final = _STARTUP_NODES.validate_python(connection.get("startup_nodes"))
    rest: Final = {key: value for key, value in connection.items() if key not in _NAMED_SETTINGS}
    store: Final = (
        RedisClusterCache(
            host=connection.get("host"),
            port=connection.get("port"),
            password=connection.get("password"),
            socket_timeout=settings.socket_timeout,
            startup_nodes=startup_nodes,
            namespace=None,
            redis_flush_size=None,
            **rest,
        )
        if startup_nodes
        else RedisCache(
            host=connection.get("host"),
            port=connection.get("port"),
            password=connection.get("password"),
            socket_timeout=settings.socket_timeout,
            startup_nodes=None,
            namespace=None,
            redis_flush_size=None,
            **rest,
        )
    )
    return SharedCleanScans(store=store, ttl_seconds=settings.ttl_seconds, writes=set())
