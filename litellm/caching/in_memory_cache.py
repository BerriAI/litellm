"""
In-Memory Cache implementation

Has 4 methods:
    - set_cache
    - get_cache
    - async_set_cache
    - async_get_cache
"""

import dataclasses
import heapq
import json
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.types.caching import RedisPipelineIncrementOperation

from pydantic import BaseModel, TypeAdapter

from litellm.constants import MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB
from litellm.litellm_core_utils.core_helpers import as_str_mapping

from .base_cache import BaseCache

DEFAULT_MAX_SIZE_IN_MEMORY: Final = 200
_UNTYPED_VALUE: Final = TypeAdapter(object)
_UNTYPED_MEMBERS: Final = TypeAdapter(list[object])


def _json_default(value: object) -> object:
    if isinstance(value, (bytes, bytearray)):
        return "0" * len(value)
    if isinstance(value, (set, frozenset)):
        return _UNTYPED_MEMBERS.validate_python(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", warnings=False)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    return type(value).__name__


def _serialize(value: object) -> str:
    try:
        if isinstance(value, BaseModel):
            return value.model_dump_json(warnings=False)
        return json.dumps(value, default=_json_default, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return repr(value)


class InMemoryCache(BaseCache):
    def __init__(
        self,
        max_size_in_memory: int | None = DEFAULT_MAX_SIZE_IN_MEMORY,
        default_ttl: int
        | None = 600,  # default ttl is 10 minutes. At maximum litellm rate limiting logic requires objects to be in memory for 1 minute
        max_size_per_item: int | None = 1024,  # 1MB = 1024KB
        clock: Callable[[], float] | None = None,
    ):
        """
        max_size_in_memory [int]: Maximum number of items in cache. done to prevent memory leaks. Use 200 items as a default
        """
        self.max_size_in_memory = (
            max_size_in_memory if max_size_in_memory is not None else DEFAULT_MAX_SIZE_IN_MEMORY
        )  # set an upper bound of 200 items in-memory
        self.default_ttl = default_ttl or 600
        self.max_size_per_item = max_size_per_item or MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB  # 1MB = 1024KB

        # in-memory cache
        self.cache_dict: dict = {}
        self.ttl_dict: dict = {}
        self.expiration_heap: list[tuple[float, str]] = []
        self._increment_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._clock = clock if clock is not None else lambda: time.time()

    def check_value_size(self, value: object):
        """
        Check if value size exceeds max_size_per_item (1MB)
        Returns True if value size is acceptable, False otherwise
        """
        try:
            # Fast path for common primitive types that are typically small
            if (
                isinstance(value, (bool, int, float, str))
                and len(str(value)) < self.max_size_per_item * MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB
            ):  # Conservative estimate
                return True

            # Direct size check for bytes objects
            if isinstance(value, bytes):
                return sys.getsizeof(value) / 1024 <= self.max_size_per_item

            # Handle special types without full conversion when possible
            if hasattr(value, "__sizeof__"):  # Use __sizeof__ if available
                size: Final = value.__sizeof__() / 1024
                return size <= self.max_size_per_item

            # Fallback for complex types
            if isinstance(value, BaseModel) and hasattr(value, "model_dump"):  # Pydantic v2
                value = value.model_dump()
            elif hasattr(value, "isoformat"):  # datetime objects
                return True  # datetime strings are always small

            # Only convert to JSON if absolutely necessary
            if not isinstance(value, (str, bytes)):
                value = json.dumps(value, default=str)

            return sys.getsizeof(value) / 1024 <= self.max_size_per_item

        except Exception:
            return False

    def _is_key_expired(self, key: str) -> bool:
        """
        Check if a specific key is expired
        """
        try:
            return self._clock() > self.ttl_dict[key]
        except KeyError:
            return False

    def _cache_keys(self) -> tuple[str, ...]:
        return tuple(self.cache_dict)  # pyright: ignore[reportUnknownVariableType]  # cache_dict is untyped legacy state

    def _remove_key(self, key: object) -> None:
        """
        Remove a key from both cache_dict and ttl_dict
        """
        self.cache_dict.pop(key, None)
        self.ttl_dict.pop(key, None)

    def _lacks_room_for(self, incoming_key: object) -> bool:
        cache_dict: Final[Mapping[object, object]] = self.cache_dict  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # cache_dict is untyped legacy state
        return len(cache_dict) + (incoming_key not in cache_dict) > self.max_size_in_memory

    def evict_cache(self, incoming_key: object = None):
        """
        Eviction policy:
        1. First, remove expired items from ttl_dict and cache_dict
        2. If the cache still has no room for incoming_key, evict items with earliest expiration times.
           A key that is already cached takes no extra room.


        This guarantees the following:
        - 1. When item ttl not set: At minimum each item will remain in memory for the default ttl
        - 2. When ttl is set: the item will remain in memory for at least that amount of time, unless cache size requires eviction
        - 3. the size of in-memory cache is bounded

        """
        current_time: Final = self._clock()

        # Step 1: Remove expired or outdated items
        while self.expiration_heap:
            expiration_time, key = self.expiration_heap[0]

            # Case 1: Heap entry is outdated
            if expiration_time != self.ttl_dict.get(key):
                heapq.heappop(self.expiration_heap)
            # Case 2: Entry is valid but expired
            elif expiration_time <= current_time:
                heapq.heappop(self.expiration_heap)
                self._remove_key(key)
            else:
                # Case 3: Entry is valid and not expired
                break

        if len(self.expiration_heap) > 2 * self.max_size_in_memory:
            self.expiration_heap = [
                entry for entry in frozenset(self.expiration_heap) if self.ttl_dict.get(entry[1]) == entry[0]
            ]
            heapq.heapify(self.expiration_heap)

        # Step 2: Evict if cache is still full
        while self.expiration_heap and self._lacks_room_for(incoming_key):
            expiration_time, key = heapq.heappop(self.expiration_heap)
            # Skip if key was removed or updated
            if self.ttl_dict.get(key) == expiration_time:
                self._remove_key(key)

        if not self.expiration_heap:
            for untracked_key in self._cache_keys():
                if not self._lacks_room_for(incoming_key):
                    break
                self._remove_key(untracked_key)

        # de-reference the removed item
        # https://www.geeksforgeeks.org/diagnosing-and-fixing-memory-leaks-in-python/
        # One of the most common causes of memory leaks in Python is the retention of objects that are no longer being used.
        # This can occur when an object is referenced by another object, but the reference is never removed.

    def allow_ttl_override(self, key: str) -> bool:
        """
        Check if ttl is set for a key
        """
        ttl_time: Final = self.ttl_dict.get(key)
        if ttl_time is None or ttl_time < self._clock():  # if ttl is not set, allow override
            return True
        else:
            return False

    def set_cache(self, key: str, value: object, **kwargs):
        # Handle the edge case where max_size_in_memory is 0
        if self.max_size_in_memory == 0:
            return  # Don't cache anything if max size is 0

        with self._write_lock:
            if kwargs.get("preserve_newer_response") is True and self._has_newer_response(key, value):
                return
            if not self.check_value_size(_UNTYPED_VALUE.validate_python(value)):
                self._remove_key(key)
                return
            # Always prune expired/outdated heap roots before inserting.
            # This keeps expiration_heap bounded even when the live cache stays
            # below max_size_in_memory and keys are reinserted after TTL expiry.
            self.evict_cache(incoming_key=key)

            self.cache_dict[key] = value
            if kwargs.get("replace_ttl") is True or self.allow_ttl_override(key):
                if "ttl" in kwargs and kwargs["ttl"] is not None:
                    self.ttl_dict[key] = self._clock() + float(kwargs["ttl"])
                    heapq.heappush(self.expiration_heap, (self.ttl_dict[key], key))
                else:
                    self.ttl_dict[key] = self._clock() + self.default_ttl
                    heapq.heappush(self.expiration_heap, (self.ttl_dict[key], key))

    def _has_newer_response(self, key: str, value: object) -> bool:
        current: Final = as_str_mapping(_UNTYPED_VALUE.validate_python(self.get_cache(key)))
        incoming: Final = as_str_mapping(value)
        if current is None or incoming is None:
            return False
        current_timestamp: Final = current.get("timestamp")
        incoming_timestamp: Final = incoming.get("timestamp")
        return (
            isinstance(current_timestamp, (int, float))
            and isinstance(incoming_timestamp, (int, float))
            and current_timestamp > incoming_timestamp
        )

    async def async_set_cache(self, key: str, value: object, **kwargs):
        self.set_cache(key=key, value=value, **kwargs)

    async def async_set_cache_pipeline(
        self, cache_list: Iterable[tuple[str, object]], ttl: object = None, **kwargs: object
    ):
        replace_ttl: Final = kwargs.get("replace_ttl") is True
        for cache_key, cache_value in cache_list:
            if ttl is not None:
                self.set_cache(key=cache_key, value=cache_value, ttl=ttl, replace_ttl=replace_ttl)
            else:
                self.set_cache(key=cache_key, value=cache_value)

    async def async_set_cache_sadd(self, key: str, value: Sequence[object], ttl: float | None):
        """
        Add value to set
        """
        # get the value
        init_value: Final = self.get_cache(key=key) or set()
        for val in value:
            init_value.add(val)
        self.set_cache(key, init_value, ttl=ttl)
        return value

    def evict_element_if_expired(self, key: str) -> bool:
        """
        Returns True if the element is expired and removed from the cache

        Returns False if the element is not expired
        """
        if self._is_key_expired(key):
            self._remove_key(key)
            return True
        return False

    def get_cache(self, key, **kwargs: object):
        if key in self.cache_dict:
            if self.evict_element_if_expired(key):
                return None
            try:
                original_cached_response: Final = self.cache_dict[key]
            except KeyError:
                return None
            try:
                cached_response = json.loads(original_cached_response)
            except Exception:
                cached_response = original_cached_response
            return cached_response
        return None

    def batch_get_cache(self, keys: Sequence[object], **kwargs: object):
        return_val: Final[list[object | None]] = []
        for k in keys:
            val = self.get_cache(key=k, **kwargs)
            return_val.append(val)
        return return_val

    def increment_cache(self, key: str, value: float, **kwargs: object) -> float:
        with self._increment_lock:
            # keep read-modify-write atomic
            init_value: Final = self.get_cache(key=key) or 0
            value = init_value + value
            self.set_cache(key, value, **kwargs)
            return value

    async def async_get_cache(self, key, **kwargs: object):
        return self.get_cache(key=key, **kwargs)

    async def async_batch_get_cache(self, keys: Sequence[object], **kwargs: object):
        return_val: Final[list[object | None]] = []
        for k in keys:
            val = self.get_cache(key=k, **kwargs)
            return_val.append(val)
        return return_val

    async def async_increment(self, key: str, value: float, **kwargs: object) -> float:
        return self.increment_cache(key=key, value=value, **kwargs)

    async def async_increment_pipeline(
        self, increment_list: list["RedisPipelineIncrementOperation"], **kwargs: object
    ) -> list[float] | None:
        results: Final[list[float]] = []
        for increment in increment_list:
            result = await self.async_increment(
                increment["key"], increment["increment_value"], ttl=increment["ttl"], **kwargs
            )
            results.append(result)
        return results

    def flush_cache(self):
        with self._write_lock:
            self.cache_dict.clear()
            self.ttl_dict.clear()
            self.expiration_heap.clear()

    async def disconnect(self):
        pass

    def delete_cache(self, key: object) -> None:
        self._remove_key(key)

    async def async_get_ttl(self, key: str) -> float | None:
        """
        Get the remaining TTL of a key in in-memory cache, in seconds
        """
        try:
            expires_at: Final = float(
                self.ttl_dict[key]  # pyright: ignore[reportUnknownArgumentType]  # ttl_dict is untyped legacy state
            )
        except KeyError:
            return None
        remaining: Final = expires_at - self._clock()
        return remaining if remaining > 0 else None

    async def async_get_oldest_n_keys(self, n: int) -> list[str]:
        """
        Get the oldest n keys in the cache
        """
        # sorted ttl dict by ttl
        sorted_ttl_dict: Final = sorted(self.ttl_dict.items(), key=lambda x: x[1])
        return [key for key, _ in sorted_ttl_dict[:n]]


class ResponseInMemoryCache(InMemoryCache):
    """
    The in-memory cache for LLM responses. Its per-item limit counts what a value holds,
    where InMemoryCache measures only the outer container.
    """

    def __init__(
        self,
        max_size_in_memory: int | None = DEFAULT_MAX_SIZE_IN_MEMORY,
        max_size_per_item: int | None = None,
    ) -> None:
        super().__init__(
            max_size_in_memory=max_size_in_memory,
            max_size_per_item=max_size_per_item or MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB,
        )

    def check_value_size(self, value: object) -> bool:
        if isinstance(value, str):
            return len(value.encode("utf-8", errors="replace")) / 1024 <= self.max_size_per_item
        if isinstance(value, (bool, int, float)) or hasattr(value, "isoformat"):
            return True
        if isinstance(value, bytes):
            return len(value) / 1024 <= self.max_size_per_item
        return len(_serialize(value).encode("utf-8", errors="replace")) / 1024 <= self.max_size_per_item
