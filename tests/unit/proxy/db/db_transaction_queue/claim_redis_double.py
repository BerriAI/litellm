from collections.abc import Awaitable, Callable, Sequence

from litellm.caching.redis_cache import RedisCache


class ClaimRedis(RedisCache):
    """One Redis shared by several workers, doing in Python what the spend claim scripts do in Lua."""

    def __init__(self, namespace: str | None = None) -> None:
        self.namespace = namespace
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        async def run(keys: Sequence[str], args: Sequence[str]) -> object:
            named = [self.check_and_fix_namespace(key=key) for key in keys]
            if len(named) == 2:
                return self._take(*named, owner=args[0], count=int(args[1]))
            held = self.hashes.get(named[0], {})
            if held.get("owner") != args[0]:
                return 0
            if len(args) == 1:
                del self.hashes[named[0]]
            else:
                held[args[1]] = args[2]
            return 1

        return run

    def _take(self, queue: str, claim: str, owner: str, count: int) -> list[str]:
        if claim not in self.hashes:
            entries = self.lists.get(queue, [])[:count]
            if not entries:
                return []
            del self.lists[queue][:count]
            self.hashes[claim] = {f"entry:{i}": entry for i, entry in enumerate(entries, 1)}
        self.hashes[claim]["owner"] = owner
        return [part for field in self.hashes[claim].items() for part in field]
