from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType

from litellm.caching.redis_cache import RedisCache, RedisPipelineIncrementOperation


def open_window_script(
    read: Callable[[str], Awaitable[object]], write: Callable[[str, str, int], Awaitable[object]]
) -> Callable[..., Awaitable[object]]:
    """What the script that opens a budget window does, for Redis doubles that cannot run Lua."""

    async def run(keys: Sequence[str], args: Sequence[object]) -> object:
        ended, now, ttl_ms = args
        held = await read(keys[0])
        if held is not None and (ended == "" or float(held) != float(ended)):
            return held
        await write(keys[0], now, ttl_ms)
        return now

    return run


class LualessRedisCache(RedisCache):
    """A RedisCache whose client is a fakeredis without Lua. Every increment it gets belongs to the window it holds."""

    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        client = self.init_async_client()
        return open_window_script(read=client.get, write=lambda key, value, ttl_ms: client.set(key, value, px=ttl_ms))

    async def async_increment_pipeline(
        self, increment_list: list[RedisPipelineIncrementOperation], **kwargs: object
    ) -> list[float] | None:
        return await super().async_increment_pipeline(
            [
                RedisPipelineIncrementOperation(
                    key=operation["key"], increment_value=operation["increment_value"], ttl=operation["ttl"]
                )
                for operation in increment_list
            ],
            **kwargs,
        )


class SharedWindowRedis(RedisCache):
    """One Redis that several limiters share, with expiry on the limiters' own clock and each call a chance to interleave."""

    def __init__(self, clock: Callable[[], float], pause: Callable[[], Awaitable[None]]) -> None:
        self._clock = clock
        self._pause = pause
        self._held: Mapping[str, tuple[object, float]] = MappingProxyType({})

    def remaining(self, key: str) -> float | None:
        held = self._held.get(key)
        return None if held is None or held[1] <= self._clock() else held[1] - self._clock()

    def value(self, key: str) -> object:
        return None if self.remaining(key) is None else self._held[key][0]

    def _put(self, key: str, value: object, ttl: float) -> None:
        self._held = MappingProxyType({**self._held, key: (value, self._clock() + ttl)})

    async def async_get_cache(self, key: str, **kwargs: object) -> object:
        await self._pause()
        return self.value(key)

    async def async_batch_get_cache(self, key_list: Sequence[str], **kwargs: object) -> dict[str, object]:
        await self._pause()
        return {key: self.value(key) for key in key_list}

    async def async_set_cache(self, key: str, value: object, **kwargs: object) -> None:
        await self._pause()
        if kwargs.get("nx") and self.value(key) is not None:
            return
        self._put(key, value, float(str(kwargs["ttl"])))

    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        async def read(key: str) -> object:
            return self.value(key)

        async def write(key: str, value: str, ttl_ms: int) -> None:
            self._put(key, value, ttl_ms / 1000)

        run = open_window_script(read=read, write=write)

        async def run_after_pause(keys: Sequence[str], args: Sequence[object]) -> object:
            await self._pause()
            return await run(keys, args)

        return run_after_pause

    async def async_increment_pipeline(
        self, increment_list: list[RedisPipelineIncrementOperation], **kwargs: object
    ) -> None:
        await self._pause()
        for operation in increment_list:
            self._increment(operation)

    def _increment(self, operation: RedisPipelineIncrementOperation) -> None:
        key = operation["key"]
        remaining = operation["window"]["remaining_ms"] / 1000
        half = operation["window"]["length_ms"] / 2000
        held = self.remaining(key)
        if held is not None and remaining < min(half, 5) and held > remaining + half:
            return
        if held is None or (held < min(half, 5) and remaining > held + half):
            self._put(key, operation["increment_value"], remaining)
            return
        self._put(key, float(str(self.value(key))) + operation["increment_value"], held)
