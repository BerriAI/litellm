"""Keeps a secret read that started before a secret manager forgot its cached copy from writing that older copy
back into the cache."""

from threading import Lock
from typing import Final
from weakref import WeakValueDictionary

from litellm.caching.caching import InMemoryCache


class _ReadEpoch:
    """Shared by the reads of one secret that started since its cached copy was last forgotten."""


class CacheWriteGuard:
    """Lets a read store its result only when the cached copy was not forgotten while the read ran."""

    def __init__(self) -> None:
        self._lock: Final = Lock()
        self._epochs: Final = WeakValueDictionary[str, _ReadEpoch]()

    def read_started(self, key: str) -> _ReadEpoch:
        with self._lock:
            epoch: Final = self._epochs.get(key)
            if epoch is not None:
                return epoch
            started: Final = _ReadEpoch()
            self._epochs[key] = started
            return started

    def store_if_current(
        self, cache: InMemoryCache, key: str, epoch: _ReadEpoch, value: object, ttl: int | None = None
    ) -> None:
        with self._lock:
            if self._epochs.get(key) is epoch:
                cache.set_cache(key, value, **({} if ttl is None else {"ttl": ttl, "replace_ttl": True}))

    def forget(self, cache: InMemoryCache, key: str) -> None:
        with self._lock:
            _ = self._epochs.pop(key, None)
            cache.delete_cache(key)
