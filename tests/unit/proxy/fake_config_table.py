import asyncio
import contextlib
import json
from collections import ChainMap
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Final


@dataclass(frozen=True, slots=True)
class StoredConfigRow:
    param_name: str
    param_value: dict[str, object]


class ConfigRows:
    def __init__(self, rows: Mapping[str, Mapping[str, object]]) -> None:
        self.serialized_rows: dict[str, str] = {name: json.dumps(dict(value)) for name, value in rows.items()}

    async def find_first(self, *, where: Mapping[str, str]) -> StoredConfigRow | None:
        name: Final = where["param_name"]
        serialized: Final = self.serialized_rows.get(name)
        await asyncio.sleep(0)
        return None if serialized is None else StoredConfigRow(param_name=name, param_value=json.loads(serialized))

    async def upsert(self, *, where: Mapping[str, str], data: Mapping[str, Mapping[str, str]]) -> None:
        self.serialized_rows[where["param_name"]] = data["update"]["param_value"]

    def stored(self, name: str) -> dict[str, object]:
        return json.loads(self.serialized_rows[name])


def _status_matches(status: str | None, condition: object) -> bool:
    if isinstance(condition, Mapping) and "in" in condition:
        return status in condition["in"]
    if isinstance(condition, Mapping) and "not" in condition:
        return status is not None and status != condition["not"]
    return status == condition


def _any_status_matches(status: str | None, conditions: object) -> bool:
    assert isinstance(conditions, Sequence)
    return any(_status_matches(status, condition["approval_status"]) for condition in conditions)


def _flattened(where: Mapping[str, object]) -> Mapping[str, object]:
    clauses: Final = where.get("AND")
    if not isinstance(clauses, Sequence):
        return where
    mappings: Final = tuple(_flattened(clause) for clause in clauses if isinstance(clause, Mapping))
    return dict(ChainMap(*mappings))


class RowsWithIds:
    def __init__(
        self, id_field: str, ids: Iterable[str], *, approval_statuses: Mapping[str, str] = MappingProxyType({})
    ) -> None:
        self._id_field: Final = id_field
        self._ids: Final = frozenset(ids)
        self._approval_statuses: Final = approval_statuses

    def _row_matches(self, row_id: str, where: Mapping[str, object]) -> bool:
        status: Final = self._approval_statuses.get(row_id)
        return (
            row_id in self._ids
            and ("OR" not in where or _any_status_matches(status, where["OR"]))
            and ("approval_status" not in where or _status_matches(status, where["approval_status"]))
        )

    async def find_many(self, *, where: Mapping[str, object]) -> list[SimpleNamespace]:
        flat_where: Final = _flattened(where)
        id_filter: Final = flat_where[self._id_field]
        assert isinstance(id_filter, Mapping)
        requested: Final = id_filter["in"]
        if not all(isinstance(row_id, str) for row_id in requested):
            raise ValueError(f"Invalid argument type. `{self._id_field}.in` should be a list of String")
        return [
            SimpleNamespace(**{self._id_field: row_id}) for row_id in requested if self._row_matches(row_id, flat_where)
        ]


class OpenTransactions:
    def __init__(self) -> None:
        self.now = 0
        self.most = 0

    def opened(self) -> None:
        self.now += 1
        self.most = max(self.most, self.now)

    def closed(self) -> None:
        self.now -= 1


class SectionLockedTransaction:
    def __init__(self, litellm_config: object, section_lock: asyncio.Lock, open_transactions: OpenTransactions) -> None:
        self.litellm_config: Final = litellm_config
        self._section_lock: Final = section_lock
        self._open_transactions: Final = open_transactions
        self._holds_section_lock = False

    async def __aenter__(self) -> "SectionLockedTransaction":
        self._open_transactions.opened()
        return self

    async def __aexit__(self, *_: object) -> None:
        self._open_transactions.closed()
        if self._holds_section_lock:
            self._section_lock.release()

    async def query_raw(self, query: str, section_name: str) -> list[dict[str, int]]:
        await self._section_lock.acquire()
        self._holds_section_lock = True
        return [{"locked": 1}]


def section_locked_transactions(
    litellm_config: object, open_transactions: OpenTransactions | None = None
) -> Callable[[], SectionLockedTransaction]:
    section_lock: Final = asyncio.Lock()
    counted: Final = open_transactions or OpenTransactions()
    return lambda: SectionLockedTransaction(litellm_config, section_lock, counted)


class ReplicaPrisma:
    def __init__(
        self,
        rows: ConfigRows,
        cached_rows: Mapping[str, Mapping[str, object]] | None = None,
        tables: Mapping[str, object] | None = None,
        writer_tables: Mapping[str, object] | None = None,
    ) -> None:
        self.rows: Final = rows
        self._cached_rows: Final = cached_rows
        self.open_transactions: Final = OpenTransactions()
        self.tx: Final = section_locked_transactions(rows, self.open_transactions)
        self.db: Final = SimpleNamespace(litellm_config=rows, **(tables or {}))
        self.writer_db: Final = (
            self.db if writer_tables is None else SimpleNamespace(litellm_config=rows, **writer_tables)
        )

    async def get_generic_data(self, key: str, value: str, table_name: str) -> SimpleNamespace | None:
        cached: Final = (
            self._cached_rows.get(value)
            if self._cached_rows is not None
            else (self.rows.stored(value) if value in self.rows.serialized_rows else None)
        )
        return None if cached is None else SimpleNamespace(param_name=value, param_value=dict(cached))


class FirstSaveHangs:
    def __init__(self, rows: ConfigRows, tables: Mapping[str, object] | None = None) -> None:
        self._replica: Final = ReplicaPrisma(rows, tables=tables)
        self.first_save_entered: Final = asyncio.Event()
        self.let_first_save_finish: Final = asyncio.Event()
        self._saves = 0

    def __getattr__(self, name: str) -> object:
        return getattr(self._replica, name)

    @contextlib.asynccontextmanager
    async def tx(self) -> AsyncIterator[SectionLockedTransaction]:
        self._saves += 1
        if self._saves == 1:
            self.first_save_entered.set()
            await self.let_first_save_finish.wait()
        async with self._replica.tx() as transaction:
            yield transaction


class _TransactionThatExpiresWaitingForHeldLocks:
    def __init__(self, transaction: SectionLockedTransaction, held: frozenset[str]) -> None:
        self.litellm_config: Final = transaction.litellm_config
        self._transaction: Final = transaction
        self._held: Final = held

    async def query_raw(self, query: str, section_name: str) -> list[dict[str, int]]:
        from prisma.errors import TransactionExpiredError

        if section_name in self._held:
            raise TransactionExpiredError("Transaction already closed: the timeout for this transaction was 5000 ms")
        return await self._transaction.query_raw(query, section_name)


class SectionLockHeldByAnotherProxy:
    def __init__(self, rows: ConfigRows, held: frozenset[str] = frozenset({"litellm_settings"})) -> None:
        self._replica: Final = ReplicaPrisma(rows)
        self._held: Final = held

    def __getattr__(self, name: str) -> object:
        return getattr(self._replica, name)

    @contextlib.asynccontextmanager
    async def tx(self) -> AsyncIterator[_TransactionThatExpiresWaitingForHeldLocks]:
        async with self._replica.tx() as transaction:
            yield _TransactionThatExpiresWaitingForHeldLocks(transaction, self._held)
