"""
A batch of daily spend a worker took out of Redis, kept in Redis until Postgres has it.

The batch leaves its queue and enters the claim in one step. Before each COMMIT the claim is told which rows that
transaction holds, under the transaction's Postgres id. When a worker dies, the next leader takes the claim over and
asks Postgres how each of those transactions ended, so it writes the rows that never landed and no others.

Taking a claim over also cuts off its last owner: a slow worker that is still alive can no longer commit from it.
"""

from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.caching.redis_cache import RedisCache
from litellm.proxy.db.db_span import db_span

_TAKE_SCRIPT: Final = """
if redis.call("EXISTS", KEYS[2]) == 0 then
    local entries = redis.call("LRANGE", KEYS[1], 0, ARGV[2] - 1)
    if #entries == 0 then
        return {}
    end
    for i, entry in ipairs(entries) do
        redis.call("HSET", KEYS[2], "entry:" .. i, entry)
    end
    redis.call("LTRIM", KEYS[1], #entries, -1)
end
redis.call("HSET", KEYS[2], "owner", ARGV[1])
return redis.call("HGETALL", KEYS[2])
"""
_RECORD_SCRIPT: Final = """
if redis.call("HGET", KEYS[1], "owner") ~= ARGV[1] then
    return 0
end
redis.call("HSET", KEYS[1], ARGV[2], ARGV[3])
return 1
"""
_RELEASE_SCRIPT: Final = """
if redis.call("HGET", KEYS[1], "owner") == ARGV[1] then
    redis.call("DEL", KEYS[1])
end
return 1
"""

_TRANSACTION_ID_SQL: Final = "SELECT txid_current()::text AS value"
# An id Postgres has yet to hand out was lost in a failover, and everything that transaction wrote went with it.
_TRANSACTION_STATUS_SQL: Final = """
SELECT CASE WHEN $1::text::bigint > txid_current() THEN 'aborted' ELSE txid_status($1::text::bigint) END AS value
"""

_ENTRY: Final = "entry:"
_TRANSACTION: Final = "transaction:"
_DROPPED: Final = "dropped:"
_FIELDS: Final = TypeAdapter(tuple[str, ...])
_ROW_KEYS: Final = TypeAdapter(tuple[str, ...])


class SpendClaimLostError(Exception):
    """Another worker took this batch over, so nothing more may be committed from here."""


class _Transaction(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


def _claim_key(redis_cache: RedisCache, queue: str) -> str:
    """The queue's own name is the hash tag, so a Redis Cluster keeps both keys on one node."""
    return f"{{{redis_cache.check_and_fix_namespace(key=queue)}}}:claim"


def _with_prefix(fields: Mapping[str, str], prefix: str) -> Mapping[str, str]:
    return MappingProxyType({name[len(prefix) :]: value for name, value in fields.items() if name.startswith(prefix)})


def _union_of_rows(encoded: Iterable[str]) -> frozenset[str]:
    return frozenset(chain.from_iterable(_ROW_KEYS.validate_json(rows) for rows in encoded))


@dataclass(frozen=True, slots=True)
class SpendClaim:
    key: str
    owner: str
    fields: Mapping[str, str]
    run_script: Callable[[str, Sequence[str], Sequence[str]], Awaitable[object]]

    @property
    def entries(self) -> tuple[str, ...]:
        by_position: Final = _with_prefix(self.fields, _ENTRY)
        return tuple(by_position[position] for position in sorted(by_position, key=int))

    @property
    def has_transactions(self) -> bool:
        return bool(_with_prefix(self.fields, _TRANSACTION))

    @property
    def dropped_rows(self) -> frozenset[str]:
        return _union_of_rows(_with_prefix(self.fields, _DROPPED).values())

    async def record_transaction(self, transaction: _Transaction, row_keys: Collection[str]) -> None:
        """Call inside the transaction, before its COMMIT, with the rows it writes."""
        async with db_span("settle_daily_tag_spend", "LiteLLM_DailyTagSpend"):
            (row,) = await transaction.query_raw(_TRANSACTION_ID_SQL)
        await self._record(f"{_TRANSACTION}{row['value']}", row_keys)

    async def record_dropped(self, row_keys: Collection[str]) -> None:
        await self._record(f"{_DROPPED}{uuid.uuid4()}", row_keys)

    async def _record(self, field: str, row_keys: Collection[str]) -> None:
        value: Final = _ROW_KEYS.dump_json(tuple(row_keys)).decode()
        if await self.run_script(_RECORD_SCRIPT, (self.key,), (self.owner, field, value)) != 1:
            raise SpendClaimLostError(f"Another worker took over the spend batch in {self.key}")

    async def settled_rows(self, transaction: _Transaction) -> frozenset[str] | None:
        """The rows nobody may write again, or None while a transaction that holds some of them is still open."""
        rows_by_transaction: Final = _with_prefix(self.fields, _TRANSACTION)
        async with db_span("settle_daily_tag_spend", "LiteLLM_DailyTagSpend"):
            statuses: Final = MappingProxyType(
                {
                    transaction_id: (await transaction.query_raw(_TRANSACTION_STATUS_SQL, transaction_id))[0]["value"]
                    for transaction_id in rows_by_transaction
                }
            )
        if "in progress" in statuses.values():
            return None
        forgotten: Final = tuple(transaction_id for transaction_id, status in statuses.items() if status is None)
        if forgotten:
            verbose_proxy_logger.error(
                "Spend tracking - Postgres no longer knows how transactions %s ended. Their spend in %s is taken as "
                "written, because writing it again could count it twice.",
                forgotten,
                self.key,
            )
        return self.dropped_rows | _union_of_rows(
            rows for transaction_id, rows in rows_by_transaction.items() if statuses[transaction_id] != "aborted"
        )

    async def release(self) -> None:
        """Forget the batch. Call once every row in it is settled."""
        await self.run_script(_RELEASE_SCRIPT, (self.key,), (self.owner,))


async def take_spend_claim(redis_cache: RedisCache, queue: str, max_entries: int) -> SpendClaim | None:
    """The batch a dead worker left behind if there is one, else the queue's oldest entries, else None."""

    async def run_script(script: str, keys: Sequence[str], args: Sequence[str]) -> object:
        return await redis_cache.async_register_script(script)(keys=keys, args=args)

    key: Final = _claim_key(redis_cache, queue)
    owner: Final = str(uuid.uuid4())
    reply: Final = _FIELDS.validate_python(await run_script(_TAKE_SCRIPT, (queue, key), (owner, str(max_entries))))
    if not reply:
        return None
    return SpendClaim(
        key=key,
        owner=owner,
        fields=MappingProxyType(dict(zip(reply[::2], reply[1::2], strict=True))),
        run_script=run_script,
    )
