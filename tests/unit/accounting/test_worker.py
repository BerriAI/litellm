import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from itertools import chain, repeat
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal, Protocol
from unittest.mock import AsyncMock, MagicMock

import pytest
from fakeredis import FakeRedis as FakeSyncRedis
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from prisma.errors import DataError, TransactionExpiredError
from pydantic import TypeAdapter

from litellm import in_memory_llm_clients_cache
from litellm.accounting import metrics
from litellm.accounting.application import apply_deliveries
from litellm.accounting.worker import flush_accounting_deliveries
from litellm.accounting.projection import Contribution
from litellm.caching.redis_cache import RedisCache
from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter, lock_teams
from litellm.proxy.db.destructive_migrations import destructive_migration_runner
from litellm.proxy.db.rollup_lock_timeout import ROLLUP_LOCK_TIMEOUT_SQL
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.accounting_delivery_repository import (
    AccountingDeliveryRepository,
    DeliveryProjection,
    LedgerTransaction,
)

_FIELDS: Final = TypeAdapter(dict[str, object])
_INCREMENTS: Final = TypeAdapter(dict[str, dict[str, float]])
_PAYLOAD: Final = json.dumps(
    {"request_id": "completed-create", "spend": 0.25, "metadata": {"accounting_entities": {"api_key": "creator"}}}
)
_CLAIMED_ROWS: Final = TypeAdapter(tuple[dict[str, object], ...])


def _lock_timeout() -> DataError:
    return DataError(
        data={
            "user_facing_error": {
                "message": "canceling statement due to lock timeout",
                "meta": {"code": "55P03", "message": "canceling statement due to lock timeout"},
            }
        }
    )


class _LedgerSQL(Protocol):
    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]: ...

    async def execute(self, query: str, *args: object) -> int: ...


class _FakeLedger(_LedgerSQL, Protocol):
    def update_key(self, *, where: object, data: object) -> None: ...


@dataclass
class _Ledger:
    pending: bool
    unavailable: bool
    spend: float = 0.0
    attempts: int = 0
    lock_timeouts: int = 0
    retry_due: bool = False

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts"):
            if (
                not self.pending
                or (self.attempts > 0) is not ("attempts > 0" in query)
                or (self.attempts and not self.retry_due)
            ):
                return ()
            return ({"delivery_id": "delivery", "attempts": self.attempts, "accounting_payload": _PAYLOAD},)
        if "SET attempts = attempts + 1" in query:
            self.attempts += 1
            return ({"delivery_id": "delivery", "attempts": self.attempts},)
        if "pending_count" in query:
            return ({"pending_count": int(self.pending), "parked_count": 0, "oldest_pending_seconds": 0},)
        return ({"batch_count": 0, "table_bytes": 0},)

    async def execute(self, query: str, *args: object) -> int:
        if "SET state = 'applied'" in query:
            self.pending = False
        return 0

    def update_key(self, *, where: object, data: object) -> None:
        if self.unavailable:
            raise OSError("database connection lost before the update")
        if self.lock_timeouts:
            self.lock_timeouts -= 1
            raise _lock_timeout()
        assert _FIELDS.validate_python(where) == {"token": "creator"}
        self.spend += _INCREMENTS.validate_python({"spend": _FIELDS.validate_python(data)["spend"]})["spend"][
            "increment"
        ]


def _deferred_total() -> float:
    instruments: Final = metrics._instruments()
    assert instruments is not None
    family: Final = instruments.deferred.collect()[0]
    return next(sample.value for sample in family.samples if sample.name == family.name + "_total")


def _transaction_over(ledger: _LedgerSQL, leader: str | None = None) -> MagicMock:
    """A transaction on a database where ``leader`` holds the drain lock, or nobody does yet."""

    async def query(statement: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if '"LiteLLM_CronJob"' in statement:
            return ({"taken_at": "2026-01-01 00:00:00"},) if leader in (None, args[0]) else ()
        return await ledger.query(statement, *args)

    transaction: Final = MagicMock()
    transaction.query_raw = AsyncMock(side_effect=query)
    transaction.execute_raw = AsyncMock(side_effect=ledger.execute)
    return transaction


def _database_over(ledger: _FakeLedger, leader: str | None = None) -> PrismaClient:
    transaction: Final = _transaction_over(ledger, leader)
    batcher: Final = MagicMock()
    batcher.litellm_verificationtoken.update_many.side_effect = ledger.update_key
    transaction.batch_.return_value.__aenter__ = AsyncMock(return_value=batcher)
    transaction.batch_.return_value.__aexit__ = AsyncMock(return_value=False)
    database: Final = MagicMock(spec=PrismaClient)
    database.tx.return_value.__aenter__ = AsyncMock(return_value=transaction)
    database.tx.return_value.__aexit__ = AsyncMock(return_value=False)
    return database


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", [False, True], ids=["without-redis", "orphaned-redis-lock"])
@pytest.mark.parametrize("scenario", ["charge", "empty", "unavailable"])
async def test_delivery_charges_the_creating_key_despite_an_orphaned_maintenance_lock(
    locked: bool, scenario: Literal["charge", "empty", "unavailable"]
) -> None:
    ledger: Final = _Ledger(pending=scenario != "empty", unavailable=scenario == "unavailable")
    database: Final = _database_over(ledger)
    writer: Final = DBSpendUpdateWriter(accounting_clock=lambda: 0.0)
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    server: Final = FakeServer()
    redis: Final = FakeRedis(server=server)
    sync_redis: Final = FakeSyncRedis(server=server)
    cache: Final = RedisCache(host="accounting-unit.example", connection_pool=sync_redis.connection_pool)
    cache_key: Final = cache._get_async_client_cache_key()
    in_memory_llm_clients_cache.set_cache(key=cache_key, value=redis)
    await redis.set("cronjob_lock:accounting_delivery", json.dumps("terminated-worker"), ex=60)
    try:
        if locked:
            writer.pod_lock_manager.redis_cache = cache
        await flush_accounting_deliveries(writer, database, logger)
        await flush_accounting_deliveries(writer, database, logger)

        assert ledger.spend == (0.25 if scenario == "charge" else 0.0)
        assert ledger.pending is (scenario == "unavailable")
        assert ledger.attempts == (1 if scenario == "unavailable" else 0)
        assert await redis.get("cronjob_lock:accounting_delivery") == json.dumps("terminated-worker").encode()
    finally:
        in_memory_llm_clients_cache.delete_cache(key=cache_key)
        await redis.aclose()
        sync_redis.close()


class _CustomerLedger:
    def __init__(self, fail_acknowledgement: bool) -> None:
        self.pending = True
        self.attempts = 0
        self.fail_acknowledgement = fail_acknowledgement
        self.daily: Mapping[str, int | float] = {}
        self.entities: Mapping[str, float] = {}

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts"):
            if not self.pending or (self.attempts > 0) is not ("attempts > 0" in query):
                return ()
            return (
                {
                    "delivery_id": "customer-delivery",
                    "attempts": self.attempts,
                    "accounting_payload": _CUSTOMER_PAYLOAD,
                },
            )
        if "SET attempts = attempts + 1" in query:
            self.attempts += 1
            return ({"delivery_id": "customer-delivery", "attempts": self.attempts},)
        return ()

    async def execute(self, query: str, *args: object) -> int:
        if query.startswith('INSERT INTO "LiteLLM_DailyCustomerMemberSpend"'):
            columns: Final = re.findall(r'"([a-z_]+)"', query.split("VALUES", 1)[0])[:-1]
            values: Final = dict(zip(columns, args, strict=True))
            self.daily = {
                name: self.daily.get(name, 0) + value
                for name, value in values.items()
                if isinstance(value, (int, float))
            }
            return 1
        if "SET state = 'applied'" not in query:
            return 0
        if self.fail_acknowledgement:
            self.fail_acknowledgement = False
            raise OSError("database connection lost before delivery acknowledgement")
        self.pending = False
        return 1

    def update_entity(self, entity: str, *, where: object, data: object) -> int:
        spend: Final = _INCREMENTS.validate_python(data)["spend"]["increment"]
        self.entities = {**self.entities, entity: self.entities.get(entity, 0.0) + spend}
        return 1


_CUSTOMER_PAYLOAD: Final = json.dumps(
    {
        "request_id": "customer-completed-request",
        "startTime": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
        "api_key": "hashed-key",
        "model": "usage-model",
        "model_group": "usage-model",
        "custom_llm_provider": "openai",
        "spend": 0.75,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "metadata": {
            CUSTOMER_USAGE_METADATA_KEY: CustomerUsageAttribution(
                customer_org_id="customer-org", customer_team_id="customer-team", customer_member_id="customer-member"
            ).model_dump_json()
        },
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_acknowledgement", (False, True))
async def test_customer_daily_and_lifetime_totals_commit_once_after_delivery_replay(
    fail_acknowledgement: bool,
) -> None:
    ledger: Final = _CustomerLedger(fail_acknowledgement)
    transaction: Final = _transaction_over(ledger)
    batcher: Final = MagicMock()
    batcher.litellm_customerorganizationtable.update_many.side_effect = partial(ledger.update_entity, "organization")
    batcher.litellm_customerteamtable.update_many.side_effect = partial(ledger.update_entity, "team")
    batcher.litellm_customermembertable.update_many.side_effect = partial(ledger.update_entity, "member")
    transaction.batch_.return_value.__aenter__ = AsyncMock(return_value=batcher)
    transaction.batch_.return_value.__aexit__ = AsyncMock(return_value=False)

    @asynccontextmanager
    async def database_transaction(*, timeout: object) -> AsyncIterator[LedgerTransaction]:
        before: Final = (ledger.pending, ledger.daily, ledger.entities)
        try:
            yield transaction
        except Exception:
            ledger.pending, ledger.daily, ledger.entities = before
            raise

    database: Final = MagicMock(spec=PrismaClient)
    database.tx.side_effect = database_transaction
    repository: Final = AccountingDeliveryRepository(database)
    writer: Final = DBSpendUpdateWriter(accounting_clock=lambda: 0.0)
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())

    async def apply(tx: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await apply_deliveries(tx, deliveries, prisma_client=database, writer=writer, proxy_logging_obj=logger)

    first: Final = await repository.apply_pending(apply)
    if fail_acknowledgement:
        assert first.failed == 1
        assert ledger.daily == {}
        assert ledger.entities == {}
        retried: Final = await repository.apply_pending(apply)
        assert retried.applied == 1
    else:
        assert first.applied == 1
    await repository.apply_pending(apply)
    await repository.apply_pending(apply)
    assert ledger.daily["spend"] == 0.75
    assert ledger.daily["prompt_tokens"] == 10
    assert ledger.daily["completion_tokens"] == 5
    assert ledger.daily["api_requests"] == 1
    assert ledger.entities == {"organization": 0.75, "team": 0.75, "member": 0.75}
    assert ledger.pending is False


@pytest.mark.asyncio
async def test_a_lock_timeout_leaves_the_delivery_for_the_next_flush_instead_of_the_retry_queue() -> None:
    ledger: Final = _Ledger(pending=True, unavailable=False, lock_timeouts=1)
    database: Final = _database_over(ledger)
    writer: Final = DBSpendUpdateWriter(accounting_clock=lambda: 0.0)
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    deferred_before: Final = _deferred_total()

    await flush_accounting_deliveries(writer, database, logger)

    assert (ledger.pending, ledger.attempts, ledger.spend) == (True, 0, 0.0)
    assert _deferred_total() == deferred_before + 1

    await flush_accounting_deliveries(writer, database, logger)

    assert (ledger.pending, ledger.attempts, ledger.spend) == (False, 0, 0.25)
    assert _deferred_total() == deferred_before + 1


@dataclass
class _CountedLedger(_Ledger):
    statements: int = 0

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        self.statements += 1
        return await super().query(query, *args)

    async def execute(self, query: str, *args: object) -> int:
        self.statements += 1
        return await super().execute(query, *args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "applied"),
    [("false", False), (" False ", False), ("true", True), ("0", True), ("", True), (None, True)],
)
async def test_a_deployment_applies_pending_deliveries_unless_delivery_is_switched_off_for_it(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, applied: bool
) -> None:
    if setting is None:
        monkeypatch.delenv("LITELLM_ACCOUNTING_DELIVERY_ENABLED", raising=False)
    else:
        monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_ENABLED", setting)
    ledger: Final = _CountedLedger(pending=True, unavailable=False)
    writer: Final = DBSpendUpdateWriter(accounting_clock=lambda: 0.0)

    await flush_accounting_deliveries(
        writer, _database_over(ledger), ProxyLogging(user_api_key_cache=UserApiKeyCache())
    )

    assert (ledger.pending, ledger.spend) == ((False, 0.25) if applied else (True, 0.0)), setting
    assert (ledger.statements > 0) is applied, f"{setting!r} sent the database {ledger.statements} statements"


@pytest.mark.asyncio
async def test_a_retried_delivery_waits_without_an_attempt_when_its_lock_timeout_message_is_translated() -> None:
    ledger: Final = _Ledger(pending=True, unavailable=False, attempts=1, retry_due=True)
    repository: Final = AccountingDeliveryRepository(_database_over(ledger))
    message: Final = "storniere Anfrage wegen Zeitüberschreitung einer Sperre"

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        raise DataError(data={"user_facing_error": {"message": message, "meta": {"code": "55P03", "message": message}}})

    result: Final = await repository.apply_pending(apply, max_attempts=2, retry_only=True)

    assert (result.deferred, result.failed, result.parked, result.error) == (1, 0, (), "LockTimeout")
    assert (ledger.pending, ledger.attempts) == (True, 1)


@pytest.mark.asyncio
async def test_a_fresh_delivery_whose_transaction_expired_backs_off_so_it_cannot_expire_on_every_flush() -> None:
    ledger: Final = _Ledger(pending=True, unavailable=False)
    repository: Final = AccountingDeliveryRepository(_database_over(ledger))

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        raise TransactionExpiredError("Transaction already closed: the timeout for this transaction was 60000 ms")

    result: Final = await repository.apply_pending(apply, retry_only=False)

    assert (result.deferred, result.failed, result.error) == (0, 1, "TransactionExpiredError")
    assert (ledger.pending, ledger.attempts) == (True, 1)


def _team_of(delivery: DeliveryProjection) -> tuple[str, ...]:
    return (str(delivery.row["request_id"]).split("-")[0],)


class _TeamLedger:
    """Deliveries due at ``retried`` earlier attempts. ``attempts`` counts only the attempts each spent here."""

    def __init__(
        self,
        held_team: str | None,
        failure: Exception,
        *delivery_ids: str,
        lost_team: str | None = None,
        retried: int = 0,
        locked_key: str | None = None,
        also_held: str | None = None,
    ) -> None:
        self.held_teams = frozenset(team for team in (held_team, also_held) if team)
        self.lock_wait_seconds = 0.0
        self.lock_timeout_seconds = SPEND_ROLLUP_LOCK_TIMEOUT_MS / 1000
        self.failure = failure
        self.lost_team = lost_team
        self.locked_key = locked_key
        self.team_lock_waits = 0
        self.retried = retried
        self.order = delivery_ids
        self.pending = frozenset(delivery_ids)
        self.deferred: frozenset[str] = frozenset()
        self.attempts: Mapping[str, int] = MappingProxyType({})
        self.errors: Mapping[str, object] = MappingProxyType({})
        self.spend: Mapping[str, float] = MappingProxyType({})

    def _current(self, row: Mapping[str, object]) -> bool:
        delivery_id: Final = str(row["delivery_id"])
        return delivery_id in self.pending and row["attempts"] == self.retried + self.attempts.get(delivery_id, 0)

    def _due(self) -> tuple[str, ...]:
        return tuple(
            delivery_id
            for delivery_id in self.order
            if delivery_id in self.pending - self.deferred and not self.attempts.get(delivery_id)
        )

    def _payload(self, delivery_id: str) -> str:
        team: Final = delivery_id.split("-")[0]
        entities: Final = {"api_key": f"{delivery_id.rsplit('-', 1)[0]}-key", "team_id": team}
        return json.dumps({"request_id": delivery_id, "spend": 0.25, "metadata": {"accounting_entities": entities}})

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts, accounting_payload"):
            if ("attempts > 0" in query) is not (self.retried > 0):
                return ()
            return tuple(
                {"delivery_id": delivery_id, "attempts": self.retried, "accounting_payload": self._payload(delivery_id)}
                for delivery_id in self._due()
            )
        if query.startswith("SELECT delivery.delivery_id, delivery.attempts"):
            if self.lost_team and any(delivery_id.startswith(self.lost_team) for delivery_id in _snapshot_ids(args[0])):
                raise ConnectionError("database connection lost")
            return tuple(filter(self._current, _CLAIMED_ROWS.validate_json(str(args[0]))))
        if "SET attempts = attempts + 1" in query:
            failed: Final = _snapshot_ids(args[0])
            self.attempts = MappingProxyType(
                {**self.attempts, **{delivery_id: self.attempts.get(delivery_id, 0) + 1 for delivery_id in failed}}
            )
            self.errors = MappingProxyType({**self.errors, **dict.fromkeys(failed, args[1])})
            return tuple(
                {"delivery_id": delivery_id, "attempts": self.retried + self.attempts[delivery_id]}
                for delivery_id in failed
            )
        if "pending_count" in query:
            return ({"pending_count": len(self.pending), "parked_count": 0, "oldest_pending_seconds": 0},)
        return ({"batch_count": 0, "table_bytes": 0},)

    async def execute(self, query: str, *args: object) -> int:
        if query == ROLLUP_LOCK_TIMEOUT_SQL:
            self.lock_timeout_seconds = int(str(args[0]).removesuffix("ms")) / 1000
        if "pg_advisory_xact_lock" in query:
            self.team_lock_waits += 1
        if "pg_advisory_xact_lock" in query and args[0] in self.held_teams:
            self.lock_wait_seconds += SPEND_ROLLUP_LOCK_TIMEOUT_MS / 1000
            raise self.failure
        if "SET state = 'applied'" in query:
            self.pending = self.pending - frozenset(_ids(args[0]))
        if query.lstrip().startswith("WITH deferred"):
            current: Final = filter(self._current, _CLAIMED_ROWS.validate_json(str(args[0])))
            deferred: Final = tuple(str(row["delivery_id"]) for row in current)
            self.deferred = self.deferred | frozenset(deferred)
            self.errors = MappingProxyType({**self.errors, **dict.fromkeys(deferred, args[1])})
        return 0

    def update_key(self, *, where: object, data: object) -> None:
        token: Final = str(_FIELDS.validate_python(where)["token"])
        if token == self.locked_key:
            self.lock_wait_seconds += self.lock_timeout_seconds
            raise _lock_timeout()
        increment: Final = _INCREMENTS.validate_python({"spend": _FIELDS.validate_python(data)["spend"]})["spend"]
        self.spend = MappingProxyType({**self.spend, token: self.spend.get(token, 0.0) + increment["increment"]})


def _ids(value: object) -> tuple[str, ...]:
    return TypeAdapter(tuple[str, ...]).validate_python(value)


def _snapshot_ids(value: object) -> tuple[str, ...]:
    return tuple(str(row["delivery_id"]) for row in _CLAIMED_ROWS.validate_json(str(value)))


def _teams(deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
    return tuple(sorted(frozenset(chain.from_iterable(map(_team_of, deliveries)))))


async def _lock_teams(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
    await lock_teams(transaction, _teams(deliveries))
    return tuple(str(delivery.row["request_id"]) for delivery in deliveries)


@pytest.mark.asyncio
@pytest.mark.parametrize("retried", [0, 8], ids=["new", "retried"])
@pytest.mark.parametrize(
    ("failure", "held_attempts", "held_deferred", "held_error"),
    [
        (_lock_timeout(), 0, True, "LockTimeout"),
        (
            TransactionExpiredError("Transaction already closed: the timeout was 60000 ms"),
            1,
            False,
            "TransactionExpiredError",
        ),
    ],
    ids=["lock-timeout", "transaction-expired"],
)
async def test_a_team_whose_lock_is_held_does_not_hold_back_another_teams_spend_in_the_same_flush(
    failure: Exception, held_attempts: int, held_deferred: bool, held_error: str, retried: int
) -> None:
    ledger: Final = _TeamLedger("held", failure, "held-1", "free-1", retried=retried)
    deferred_before: Final = _deferred_total()

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.pending == {"held-1"}
    assert ledger.spend == {"free-key": 0.25}
    assert ledger.attempts.get("held-1", 0) == held_attempts
    assert ("held-1" in ledger.deferred) is held_deferred
    assert ledger.errors == {"held-1": held_error}
    assert _deferred_total() == deferred_before + int(held_deferred)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held_team", "locked_key", "retried", "waiting", "team_lock_waits"),
    [
        ("team", None, 8, {"team-a-1", "team-b-1", "team-a-2"}, 1),
        (None, "team-b-key", 8, {"team-b-1"}, 5),
        (None, "team-b-key", 0, {"team-a-1", "team-b-1", "team-a-2"}, 1),
    ],
    ids=["the-teams-lock", "one-key-row", "one-key-row-on-new-rows"],
)
async def test_a_lock_timeout_holds_back_a_whole_batch_unless_it_holds_retries_and_only_a_row_was_locked(
    held_team: str | None, locked_key: str | None, retried: int, waiting: set[str], team_lock_waits: int
) -> None:
    ledger: Final = _TeamLedger(
        held_team, _lock_timeout(), "team-a-1", "team-b-1", "team-a-2", retried=retried, locked_key=locked_key
    )

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.pending == waiting
    assert ledger.deferred == waiting
    assert ledger.attempts == {}
    assert ledger.errors == dict.fromkeys(waiting, "LockTimeout")
    assert ledger.team_lock_waits == team_lock_waits


@pytest.mark.asyncio
async def test_a_flush_under_a_held_team_lock_gives_up_on_a_locked_key_row_in_the_other_teams_batch_within_100_ms() -> (
    None
):
    ledger: Final = _TeamLedger("c", _lock_timeout(), "a-1", "b-1", "c-1", retried=8, locked_key="b-key")

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.pending == {"b-1", "c-1"}
    assert (ledger.deferred, ledger.attempts) == ({"b-1", "c-1"}, {})
    assert ledger.lock_wait_seconds == pytest.approx(2 * SPEND_ROLLUP_LOCK_TIMEOUT_MS / 1000 + 0.1)


@pytest.mark.asyncio
async def test_a_split_that_runs_out_of_time_leaves_the_untried_teams_due_at_the_head_of_the_queue() -> None:
    ledger: Final = _TeamLedger("held", _lock_timeout(), "free-1", "held-1", "late-1")
    ticks: Final = chain((0.0, 0.0), repeat(10.0))
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: next(ticks))

    result: Final = await repository.apply_pending(_lock_teams, retry_only=False, lock_group=_team_of)

    assert (result.applied, result.deferred, result.failed) == (1, 2, 0)
    assert ledger.pending == {"held-1", "late-1"}
    assert (ledger.deferred, ledger.attempts) == ({"held-1"}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("retried", [0, 8], ids=["new", "retried"])
async def test_a_split_under_two_held_teams_bills_the_free_team_and_backs_both_off_within_two_lock_waits(
    retried: int,
) -> None:
    ledger: Final = _TeamLedger(
        "held", _lock_timeout(), "held-1", "free-1", "other-1", retried=retried, also_held="other"
    )
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: ledger.lock_wait_seconds)

    result: Final = await repository.apply_pending(_lock_teams, batch_size=3, retry_batch_size=3, lock_group=_team_of)

    assert (result.applied, result.deferred, result.failed) == (1, 2, 0)
    assert ledger.pending == {"held-1", "other-1"}
    assert ledger.deferred == {"held-1", "other-1"}
    assert ledger.attempts == {}
    assert ledger.lock_wait_seconds == 2 * SPEND_ROLLUP_LOCK_TIMEOUT_MS / 1000


@pytest.mark.asyncio
async def test_retries_whose_halves_expire_past_the_time_limit_retry_only_the_first_delivery_alone() -> None:
    names: Final = tuple(f"{team}-{index}" for index in range(8) for team in "ab")
    ledger: Final = _TeamLedger(None, _lock_timeout(), *names, retried=8)
    database: Final = _SlowDatabase()
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=database.clock)

    result: Final = await repository.apply_pending(database.apply, retry_batch_size=16, lock_group=_team_of)

    assert database.batches == (16, 8, 1)
    assert (result.applied, result.failed, result.deferred) == (1, 0, 15)
    assert ledger.pending == set(names[1:])
    assert (ledger.deferred, ledger.attempts) == (frozenset(), {})


@pytest.mark.asyncio
async def test_retries_under_a_held_team_lock_bill_the_other_teams_together_in_one_batch_that_waits_on_no_lock() -> (
    None
):
    ledger: Final = _TeamLedger("c", _lock_timeout(), "a-1", "a-2", "b-1", "c-1", retried=8)
    database: Final = _LockedKeyRows(5.0)
    repository: Final = AccountingDeliveryRepository(
        _database_over(ledger), clock=lambda: database.clock() + ledger.lock_wait_seconds
    )

    result: Final = await repository.apply_pending(
        database.apply,
        retry_batch_size=4,
        lock_group=_team_of,
        apply_without_waiting=database.apply_without_waiting,
    )

    assert result.committed == (("a-1", "a-2", "b-1"),)
    assert (result.applied, result.failed, result.deferred) == (3, 0, 1)
    assert ledger.pending == {"c-1"}
    assert (ledger.deferred, ledger.attempts) == ({"c-1"}, {})
    assert ledger.lock_wait_seconds == SPEND_ROLLUP_LOCK_TIMEOUT_MS / 1000


@pytest.mark.asyncio
async def test_retries_under_a_held_team_lock_whose_other_teams_batch_expires_are_still_halved() -> (
    None
):
    ledger: Final = _TeamLedger("c", _lock_timeout(), "a-1", "a-2", "b-1", "c-1", retried=8)
    database: Final = _SlowDatabase()
    repository: Final = AccountingDeliveryRepository(
        _database_over(ledger), clock=lambda: database.clock() + ledger.lock_wait_seconds
    )

    result: Final = await repository.apply_pending(
        database.apply, retry_batch_size=4, lock_group=_team_of, apply_without_waiting=database.apply
    )

    assert database.batches == (4, 3, 1, 2, 1)
    assert (result.applied, result.failed, result.deferred) == (2, 0, 2)
    assert ledger.pending == {"b-1", "c-1"}
    assert (ledger.deferred, ledger.attempts) == ({"c-1"}, {})


@pytest.mark.asyncio
async def test_retries_under_a_held_team_lock_whose_other_teams_batch_lost_the_database_retry_only_one_alone() -> None:
    names: Final = ("a-1", "a-2", "a-3", "b-1", "b-2", "d-1", "c-1")
    ledger: Final = _TeamLedger("c", _lock_timeout(), *names, retried=8)
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
        _ = await _lock_teams(transaction, deliveries)
        raise ConnectionError("database connection lost")

    result: Final = await repository.apply_pending(
        apply, retry_batch_size=len(names), lock_group=_team_of, apply_without_waiting=apply
    )

    assert (result.applied, result.failed, result.deferred) == (0, 1, 6)
    assert ledger.pending == set(names)
    assert (ledger.deferred, ledger.attempts) == ({"c-1"}, {"a-1": 1})


class _SlowDatabase:
    """Every batch of more than one delivery outlives the 60 s transaction timeout, and each single takes 3 s."""

    def __init__(self) -> None:
        self.now = 0.0
        self.batches: tuple[int, ...] = ()

    def clock(self) -> float:
        return self.now

    async def apply(
        self, transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]
    ) -> tuple[str, ...]:
        self.batches = (*self.batches, len(deliveries))
        applied: Final = await _lock_teams(transaction, deliveries)
        if len(deliveries) > 1:
            self.now += 60
            raise TransactionExpiredError("Transaction already closed: the timeout was 60000 ms")
        self.now += 3
        return applied


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("names", "seconds_per_wait", "waits", "deferred", "applied"),
    [
        (
            ("alpha-hot-1", "alpha-hot-2", "alpha-cold-1", "beta-hot-1", "beta-hot-2", "gamma-cold-1"),
            1.0,
            6,
            {"alpha-hot-1", "alpha-hot-2", "beta-hot-1", "beta-hot-2", "gamma-cold-1"},
            {"alpha-cold-1"},
        ),
        (
            ("alpha-hot-1", "alpha-hot-2", "alpha-cold-1", "beta-hot-1", "beta-hot-2", "gamma-cold-1"),
            5.0,
            2,
            {"alpha-hot-1", "alpha-hot-2", "alpha-cold-1"},
            set(),
        ),
        (("alpha-cold-1", "alpha-hot-1", "gamma-cold-1"), 5.0, 2, {"alpha-hot-1", "gamma-cold-1"}, {"alpha-cold-1"}),
    ],
    ids=["one-second-lock-timeout", "five-second-lock-timeout", "free-key-before-locked-key-on-one-team"],
)
async def test_retries_that_hit_a_locked_key_row_are_halved_and_bill_the_free_rows_reached_in_time(
    names: tuple[str, ...], seconds_per_wait: float, waits: int, deferred: set[str], applied: set[str]
) -> None:
    ledger: Final = _TeamLedger(None, _lock_timeout(), *names, retried=8)
    database: Final = _LockedKeyRows(seconds_per_wait, "alpha-hot", "beta-hot")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=database.clock)

    await repository.apply_pending(database.apply, retry_batch_size=len(names), lock_group=_team_of)

    assert len(database.waits) == waits
    assert ledger.pending == set(names) - applied
    assert (ledger.deferred, ledger.attempts) == (deferred, {})


@pytest.mark.asyncio
async def test_retries_under_a_held_team_lock_each_settle_on_their_own_outcome_until_the_halving_deadline() -> (
    None
):
    names: Final = ("b-busy-1", "a-bad-1", "a-hot-1", "a-hot-2", "a-hot-3", "c-cold-1")
    ledger: Final = _TeamLedger("c", _lock_timeout(), *names, retried=8)
    database: Final = _LockedKeyRows(2.0, "a-hot", busy_keys=frozenset({"b-busy"}), poisoned_keys=frozenset({"a-bad"}))
    repository: Final = AccountingDeliveryRepository(
        _database_over(ledger), clock=lambda: database.clock() + ledger.lock_wait_seconds
    )

    await repository.apply_pending(
        database.apply,
        retry_batch_size=len(names),
        lock_group=_team_of,
        apply_without_waiting=database.apply_without_waiting,
    )

    assert len(database.waits) == 3
    assert ledger.pending == set(names) - {"b-busy-1"}
    assert (ledger.deferred, ledger.attempts) == ({"a-hot-1", "c-cold-1"}, {"a-bad-1": 1})


@pytest.mark.asyncio
async def test_a_free_key_retried_ahead_of_a_locked_key_on_its_team_is_billed_while_another_teams_lock_is_held() -> (
    None
):
    names: Final = ("alpha-cold-1", "alpha-hot-1", "c-cold-1", "gamma-cold-1")
    ledger: Final = _TeamLedger("c", _lock_timeout(), *names, retried=8)
    database: Final = _LockedKeyRows(5.0, "alpha-hot")
    repository: Final = AccountingDeliveryRepository(
        _database_over(ledger), clock=lambda: database.clock() + ledger.lock_wait_seconds
    )

    await repository.apply_pending(
        database.apply,
        retry_batch_size=len(names),
        lock_group=_team_of,
        apply_without_waiting=database.apply_without_waiting,
    )

    assert len(database.waits) == 1
    assert ledger.lock_wait_seconds == SPEND_ROLLUP_LOCK_TIMEOUT_MS / 1000
    assert ledger.pending == set(names) - {"alpha-cold-1"}
    assert (ledger.deferred, ledger.attempts) == ({"alpha-hot-1", "c-cold-1", "gamma-cold-1"}, {})


class _LockedKeyRows:
    """Each batch that charges a locked key waits ``seconds_per_wait`` on its row and times out, while one that charges
    a busy key waits as long and then applies. A batch holding a poisoned key fails before it charges any key, and a
    batch tried without waiting times out at once on a locked or busy key."""

    def __init__(
        self,
        seconds_per_wait: float,
        *locked_keys: str,
        busy_keys: frozenset[str] = frozenset(),
        poisoned_keys: frozenset[str] = frozenset(),
    ) -> None:
        self.seconds_per_wait = seconds_per_wait
        self.locked_keys = frozenset(locked_keys)
        self.busy_keys = busy_keys
        self.poisoned_keys = poisoned_keys
        self.waits: tuple[tuple[str, ...], ...] = ()

    def clock(self) -> float:
        return self.seconds_per_wait * len(self.waits)

    async def apply(
        self, transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]
    ) -> tuple[str, ...]:
        return await self._charge(transaction, deliveries, waits=True)

    async def apply_without_waiting(
        self, transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]
    ) -> tuple[str, ...]:
        return await self._charge(transaction, deliveries, waits=False)

    async def _charge(
        self, transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...], *, waits: bool
    ) -> tuple[str, ...]:
        applied: Final = await _lock_teams(transaction, deliveries)
        keys: Final = frozenset(delivery_id.rsplit("-", 1)[0] for delivery_id in applied)
        held: Final = keys & (self.locked_keys | self.busy_keys)
        if keys & self.poisoned_keys:
            raise ValueError("poisoned delivery")
        if held and waits:
            self.waits = (*self.waits, applied)
        if keys & self.locked_keys or (held and not waits):
            raise _lock_timeout()
        return applied


@pytest.mark.asyncio
async def test_a_connection_lost_partway_through_a_split_keeps_the_teams_that_already_committed() -> None:
    ledger: Final = _TeamLedger("held", _lock_timeout(), "free-1", "held-1", "lost-1", lost_team="lost")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger))

    result: Final = await repository.apply_pending(_lock_teams, retry_only=False, lock_group=_team_of)

    assert (result.applied, result.deferred) == (1, 2)
    assert result.committed == (("free-1",),)
    assert ledger.pending == {"held-1", "lost-1"}
    assert (ledger.deferred, ledger.attempts) == ({"held-1"}, {})


class _RetryLedger:
    """Retried deliveries, all due, claimed in the given order. Retaking a batch holding a delivery in ``lost`` loses
    the connection."""

    def __init__(self, *delivery_ids: str, lost: frozenset[str] = frozenset()) -> None:
        self.order = delivery_ids
        self.lost = lost
        self.pending = frozenset(delivery_ids)
        self.parked: frozenset[str] = frozenset()
        self.backed_off: frozenset[str] = frozenset()
        self.deferred: frozenset[str] = frozenset()
        self.retaken: tuple[tuple[str, ...], ...] = ()
        self.attempts: Mapping[str, int] = MappingProxyType({delivery_id: 1 for delivery_id in delivery_ids})

    def _due(self, delivery_id: str) -> bool:
        return delivery_id in self.pending and delivery_id not in self.backed_off | self.deferred

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts, accounting_payload"):
            if "attempts > 0" not in query:
                return ()
            due: Final = tuple(delivery_id for delivery_id in self.order if self._due(delivery_id))
            return tuple(
                {
                    "delivery_id": delivery_id,
                    "attempts": self.attempts[delivery_id],
                    "accounting_payload": json.dumps({"request_id": delivery_id, "spend": 0.25}),
                }
                for delivery_id in due[: TypeAdapter(int).validate_python(args[0])]
            )
        if query.startswith("SELECT delivery.delivery_id, delivery.attempts"):
            retaken: Final = _CLAIMED_ROWS.validate_json(str(args[0]))
            self.retaken = (*self.retaken, tuple(str(row["delivery_id"]) for row in retaken))
            if self.lost & frozenset(self.retaken[-1]):
                raise ConnectionError("database connection lost while retaking retries")
            return tuple(
                row
                for row in retaken
                if self._due(str(row["delivery_id"])) and self.attempts[str(row["delivery_id"])] == row["attempts"]
            )
        if "SET attempts = attempts + 1" in query:
            failed: Final = tuple(str(row["delivery_id"]) for row in _CLAIMED_ROWS.validate_json(str(args[0])))
            self.attempts = MappingProxyType(
                {**self.attempts, **{delivery_id: self.attempts[delivery_id] + 1 for delivery_id in failed}}
            )
            self.backed_off = self.backed_off | frozenset(failed)
            if args[2] == "parked":
                self.parked = self.parked | frozenset(failed)
                self.pending = self.pending - frozenset(failed)
            return tuple({"delivery_id": delivery_id, "attempts": self.attempts[delivery_id]} for delivery_id in failed)
        raise AssertionError(f"Unexpected ledger query: {query}")

    async def execute(self, query: str, *args: object) -> int:
        if "SET state = 'applied'" in query:
            self.pending = self.pending - frozenset(_ids(args[0]))
            return len(_ids(args[0]))
        if query.lstrip().startswith("WITH deferred"):
            self.deferred = self.deferred | frozenset(_snapshot_ids(args[0]))
            return len(_snapshot_ids(args[0]))
        raise AssertionError(f"Unexpected ledger statement: {query}")

    def update_key(self, *, where: object, data: object) -> None:
        raise AssertionError("Retried deliveries in these tests charge no key")


def _raising_for(
    failing: str, error: Exception
) -> Callable[[LedgerTransaction, tuple[DeliveryProjection, ...]], Awaitable[tuple[str, ...]]]:
    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
        delivery_ids: Final = tuple(str(delivery.row["request_id"]) for delivery in deliveries)
        if failing in delivery_ids:
            raise error
        return delivery_ids

    return apply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "parks"),
    [
        (RuntimeError("the apply callback failed for one delivery"), False),
        (TransactionExpiredError("Transaction already closed: the timeout was 60000 ms"), False),
        (ValueError("Invalid projected destination"), True),
    ],
    ids=["callback-runtime-error", "transaction-expired", "rejected-row"],
)
async def test_a_failed_batch_of_retries_applies_the_others_and_fails_only_the_delivery_that_raised(
    error: Exception, parks: bool
) -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)

    result: Final = await repository.apply_pending(
        _raising_for("r2", error), retry_only=True, max_attempts=2, retry_batch_size=3
    )

    assert result.committed == (("r1",), ("r3",))
    assert (result.applied, result.failed, result.parked) == (2, 1, ("r2",) if parks else ())
    assert ledger.retaken == (("r1",), ("r2", "r3"), ("r2",), ("r3",)), "only the half that failed is halved again"
    assert ledger.attempts == {"r1": 1, "r2": 2, "r3": 1}
    assert ledger.pending == (frozenset() if parks else {"r2"})


@pytest.mark.asyncio
async def test_a_retry_whose_teams_cannot_be_read_parks_alone_while_the_other_retries_are_billed() -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)

    def teams(delivery: DeliveryProjection) -> tuple[str, ...]:
        if delivery.row["request_id"] == "r2":
            raise KeyError("entity_id")
        return ("team",)

    result: Final = await repository.apply_pending(
        _raising_for("r2", KeyError("entity_id")), retry_only=True, max_attempts=2, retry_batch_size=3, lock_group=teams
    )

    assert result.committed == (("r1",), ("r3",))
    assert (result.applied, result.failed, result.parked) == (2, 1, ("r2",))
    assert ledger.pending == frozenset()


@pytest.mark.asyncio
async def test_a_batch_of_retries_that_lost_the_database_retries_only_its_first_delivery_alone() -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)

    result: Final = await repository.apply_pending(
        _raising_for("r1", ConnectionError("database connection lost")), retry_only=True, retry_batch_size=3
    )

    assert (result.applied, result.failed, result.deferred, result.parked) == (0, 1, 2, ())
    assert ledger.attempts == {"r1": 2, "r2": 1, "r3": 1}
    assert ledger.pending == {"r1", "r2", "r3"}


@pytest.mark.asyncio
async def test_retries_after_the_first_applies_alone_keep_going_past_a_half_that_fails_and_settles() -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3", "r4", "r5")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
        delivery_ids: Final = tuple(str(delivery.row["request_id"]) for delivery in deliveries)
        if len(delivery_ids) == 5:
            raise ConnectionError("database connection lost")
        if "r2" in delivery_ids:
            raise ValueError("Invalid projected destination")
        return delivery_ids

    result: Final = await repository.apply_pending(apply, retry_only=True, max_attempts=2, retry_batch_size=5)

    assert result.committed == (("r1",), ("r3", "r4", "r5"))
    assert (result.applied, result.failed, result.deferred, result.parked) == (4, 1, 0, ("r2",))
    assert ledger.pending == frozenset()


@pytest.mark.asyncio
async def test_a_retry_raising_an_os_error_backs_off_alone_while_its_neighbours_apply() -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)
    apply: Final = _raising_for("r2", OSError("the apply callback hit a broken pipe for one delivery"))

    async def flush() -> tuple[int, int, int]:
        result: Final = await repository.apply_pending(apply, retry_only=True, retry_batch_size=3)
        return result.applied, result.failed, result.deferred

    assert await flush() == (1, 1, 1), "the first delivery applied alone, so the rest is halved until one fails alone"
    assert await flush() == (1, 0, 0)
    assert await flush() == (0, 0, 0)
    assert ledger.attempts == {"r1": 1, "r2": 2, "r3": 1}
    assert ledger.pending == {"r2"}


@pytest.mark.asyncio
async def test_a_retry_applied_before_a_retake_loses_the_connection_stays_committed_and_the_pass_stops() -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3", lost=frozenset({"r2"}))
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)
    batches: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
        delivery_ids: Final = tuple(str(delivery.row["request_id"]) for delivery in deliveries)
        await batches.put(delivery_ids)
        if len(delivery_ids) > 1:
            raise RuntimeError("the batch failed")
        return delivery_ids

    result: Final = await repository.apply_pending(apply, retry_only=True, retry_batch_size=3)

    assert result.committed == (("r1",),), "the delivery applied before the lost retake still refreshes caches"
    assert (result.applied, result.failed, result.deferred, result.error) == (1, 1, 1, "ConnectionError")
    assert [batches.get_nowait() for _ in range(2)] == [("r1", "r2", "r3"), ("r1",)]
    assert batches.empty(), "the deliveries whose retake failed never reached the apply callback"
    assert ledger.attempts == {"r1": 1, "r2": 2, "r3": 1}
    assert ledger.pending == {"r2", "r3"}


@pytest.mark.asyncio
async def test_retries_left_when_the_halving_runs_out_of_time_stay_untouched() -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    ticks: Final = chain((0.0, 0.0, 0.0), repeat(10.0))
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: next(ticks))

    result: Final = await repository.apply_pending(
        _raising_for("r3", RuntimeError("the apply callback failed for one delivery")),
        retry_only=True,
        retry_batch_size=3,
    )

    assert (result.applied, result.failed, result.deferred, result.error) == (1, 0, 2, "SplitLimitReached")
    assert ledger.attempts == {"r1": 1, "r2": 1, "r3": 1}
    assert ledger.pending == {"r2", "r3"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("taken", "committed"), [("r1", (("r2", "r3"),)), ("r2", (("r1",), ("r3",)))], ids=["first-taken", "middle-taken"]
)
async def test_a_halved_retry_pass_skips_a_delivery_another_worker_took_and_applies_the_rest(
    taken: str, committed: tuple[tuple[str, ...], ...]
) -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)
    batch_failed: Final = asyncio.Event()

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> tuple[str, ...]:
        delivery_ids: Final = tuple(str(delivery.row["request_id"]) for delivery in deliveries)
        if len(delivery_ids) > 1 and not batch_failed.is_set():
            batch_failed.set()
            ledger.attempts = MappingProxyType({**ledger.attempts, taken: 2})
            raise RuntimeError(f"the batch failed while another worker retried {taken}")
        return delivery_ids

    result: Final = await repository.apply_pending(apply, retry_only=True, retry_batch_size=3)

    assert result.committed == committed
    assert (result.applied, result.failed, result.deferred, result.error) == (2, 0, 1, "ClaimLost")
    assert ledger.pending == {taken}
    assert ledger.attempts == {"r1": 1, "r2": 1, "r3": 1, taken: 2}, "the delivery the other worker took is left to it"


class _RetryBacklog:
    """Due retried deliveries that each charge the same key."""

    def __init__(self, *delivery_ids: str) -> None:
        self.pending = delivery_ids
        self.acknowledged: tuple[tuple[str, ...], ...] = ()
        self.spend = 0.0

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts, accounting_payload"):
            if "attempts > 0" not in query:
                return ()
            return tuple(
                {
                    "delivery_id": delivery_id,
                    "attempts": 1,
                    "accounting_payload": json.dumps(
                        {
                            "request_id": delivery_id,
                            "spend": 0.25,
                            "metadata": {"accounting_entities": {"api_key": "creator"}},
                        }
                    ),
                }
                for delivery_id in self.pending[: TypeAdapter(int).validate_python(args[0])]
            )
        if "pending_count" in query:
            return ({"pending_count": len(self.pending), "parked_count": 0, "oldest_pending_seconds": 0},)
        if "table_bytes" in query:
            return ({"batch_count": 0, "table_bytes": 0},)
        raise AssertionError(f"Unexpected ledger query: {query}")

    async def execute(self, query: str, *args: object) -> int:
        if "SET state = 'applied'" not in query:
            return 0
        applied: Final = _ids(args[0])
        self.acknowledged = (*self.acknowledged, applied)
        self.pending = tuple(delivery_id for delivery_id in self.pending if delivery_id not in applied)
        return len(applied)

    def update_key(self, *, where: object, data: object) -> None:
        assert _FIELDS.validate_python(where) == {"token": "creator"}
        self.spend += _INCREMENTS.validate_python({"spend": _FIELDS.validate_python(data)["spend"]})["spend"][
            "increment"
        ]


@pytest.mark.asyncio
async def test_a_flush_applies_due_retries_together_up_to_the_configured_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "2")
    monkeypatch.setattr("litellm.accounting.worker.time", SimpleNamespace(monotonic=lambda: 0.0))
    ledger: Final = _RetryBacklog("r1", "r2", "r3")

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.acknowledged == (("r1", "r2"), ("r3",)), "retries apply in batches of the configured size"
    assert ledger.pending == ()
    assert ledger.spend == 0.75


class _SplitBacklog(_RetryBacklog):
    """Due retries where any batch holding ``bad`` fails, and the drain time limit passes once a half has committed."""

    def __init__(self, *delivery_ids: str) -> None:
        super().__init__(*delivery_ids)
        self.now = 0.0

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery.delivery_id, delivery.attempts"):
            return tuple(
                row for row in _CLAIMED_ROWS.validate_json(str(args[0])) if str(row["delivery_id"]) in self.pending
            )
        if "SET attempts = attempts + 1" in query:
            return ()
        return await super().query(query, *args)

    async def execute(self, query: str, *args: object) -> int:
        if "SET state = 'applied'" in query and "bad" in _ids(args[0]):
            raise RuntimeError("this batch cannot be applied")
        applied: Final = await super().execute(query, *args)
        if self.acknowledged:
            self.now = 31.0
        return applied


def _refresh_recording_writer(refreshed: list[int]) -> DBSpendUpdateWriter:  # mutable-ok: the test reads what was refreshed
    class RefreshRecordingWriter(DBSpendUpdateWriter):
        @staticmethod
        async def invalidate_accounting_entities(
            contributions: tuple[Contribution, ...], proxy_logging_obj: ProxyLogging
        ) -> None:
            refreshed.append(len(contributions))
            await DBSpendUpdateWriter.invalidate_accounting_entities(contributions, proxy_logging_obj)

    return RefreshRecordingWriter(accounting_clock=lambda: 0.0)


@pytest.mark.asyncio
async def test_a_retry_split_that_crosses_the_drain_time_limit_still_refreshes_caches_for_the_half_it_committed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "4")
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_DRAIN_TIMEOUT_SECONDS", "30")
    refreshed: Final[list[int]] = []  # mutable-ok: filled by the writer as each committed batch is refreshed
    ledger: Final = _SplitBacklog("r1", "r2", "bad", "r4")
    monkeypatch.setattr("litellm.accounting.worker.time", SimpleNamespace(monotonic=lambda: ledger.now))

    await flush_accounting_deliveries(
        _refresh_recording_writer(refreshed),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.acknowledged == (("r1", "r2"),), "the first half committed before the time limit passed"
    assert ledger.pending == ("bad", "r4"), "the second half is not started past the time limit"
    assert len(refreshed) == 1, "the committed half reached the cache refresh"


class _KeySwappedLedger(_Ledger):
    def update_key(self, *, where: object, data: object) -> None:
        raise DataError(
            {
                "user_facing_error": {
                    "message": "there is no unique or exclusion constraint matching the ON CONFLICT specification"
                }
            }
        )


@pytest.mark.asyncio
async def test_a_delivery_rejected_for_its_conflict_key_rechecks_the_key_after_its_transaction_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(destructive_migration_runner, "_wide_team_spend_key", True)
    monkeypatch.setattr(destructive_migration_runner, "_finished", False)
    monkeypatch.setattr(destructive_migration_runner, "_pending", ())
    database: Final = _database_over(_KeySwappedLedger(pending=True, unavailable=False))
    open_transactions: Final[list[bool]] = []
    reads_inside_a_transaction: Final[list[bool]] = []

    async def enter() -> object:
        open_transactions.append(True)
        return transaction

    async def leave(*_: object) -> bool:
        _ = open_transactions.pop()
        return False

    async def read(_statement: str, *_args: object) -> tuple[Mapping[str, object], ...]:
        reads_inside_a_transaction.append(bool(open_transactions))
        return ()

    transaction: Final = database.tx.return_value.__aenter__.return_value
    database.tx.return_value.__aenter__ = AsyncMock(side_effect=enter)
    database.tx.return_value.__aexit__ = AsyncMock(side_effect=leave)
    database.db = SimpleNamespace(query_raw=read)

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0), database, ProxyLogging(user_api_key_cache=UserApiKeyCache())
    )

    assert reads_inside_a_transaction
    assert not any(reads_inside_a_transaction)
    assert destructive_migration_runner.defaulted_key_columns("LiteLLM_DailyTeamSpend") == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(("lock_holder", "applied"), [("this-pod", True), ("another-pod", False)])
async def test_a_flush_applies_deliveries_only_on_the_pod_that_takes_the_drain_lock_and_releases_it_when_it_ends(
    lock_holder: str, applied: bool
) -> None:
    ledger: Final = _Ledger(pending=True, unavailable=False)
    writer: Final = DBSpendUpdateWriter(accounting_clock=lambda: 0.0)
    writer.pod_lock_manager.pod_id = "this-pod"
    database: Final = _database_over(ledger, lock_holder)

    await flush_accounting_deliveries(writer, database, ProxyLogging(user_api_key_cache=UserApiKeyCache()))

    transaction: Final = database.tx.return_value.__aenter__.return_value
    taken: Final = [call.args[1:] for call in transaction.query_raw.call_args_list if "LiteLLM_CronJob" in call.args[0]]
    released: Final = [
        call.args[1:] for call in transaction.execute_raw.call_args_list if "LiteLLM_CronJob" in call.args[0]
    ]
    assert (ledger.pending, ledger.spend) == ((False, 0.25) if applied else (True, 0.0))
    assert taken == [("this-pod", 60.0)], "the lock is taken once a flush for 60 seconds and never extended"
    assert released == ([("this-pod", "2026-01-01 00:00:00")] if applied else []), "only the lock this flush took"


@pytest.mark.asyncio
async def test_a_flush_that_fails_partway_still_releases_the_drain_lock() -> None:
    ledger: Final = _Ledger(pending=True, unavailable=False)
    database: Final = _database_over(ledger)
    transaction: Final = database.tx.return_value.__aenter__.return_value
    answer: Final = transaction.query_raw.side_effect

    async def fail_after_the_first_batch(statement: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if ledger.spend and "LiteLLM_CronJob" not in statement:
            raise ConnectionError("the database went away")
        return await answer(statement, *args)

    transaction.query_raw.side_effect = fail_after_the_first_batch

    with pytest.raises(ConnectionError):
        await flush_accounting_deliveries(
            DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
            database,
            ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        )

    assert [call.args[0] for call in transaction.execute_raw.call_args_list if "LiteLLM_CronJob" in call.args[0]]


@pytest.mark.asyncio
async def test_the_longest_a_ledger_transaction_may_run_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_TRANSACTION_TIMEOUT_SECONDS", "20")
    database: Final = _database_over(_Ledger(pending=True, unavailable=False))

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0), database, ProxyLogging(user_api_key_cache=UserApiKeyCache())
    )

    assert {call.kwargs["timeout"].total_seconds() for call in database.tx.call_args_list} == {20.0}


class _BusyBacklog(_RetryBacklog):
    """Due retries behind new deliveries that never run out, where every claim of new deliveries takes ten seconds."""

    def __init__(self, *delivery_ids: str) -> None:
        super().__init__(*delivery_ids)
        self.now = 0.0
        self.fresh_claims = 0

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts, accounting_payload") and "attempts > 0" not in query:
            self.now += 10.0
            self.fresh_claims += 1
            return tuple(
                {
                    "delivery_id": f"fresh-{self.fresh_claims}-{row}",
                    "attempts": 0,
                    "accounting_payload": json.dumps(
                        {
                            "request_id": f"fresh-{self.fresh_claims}-{row}",
                            "spend": 0.25,
                            "metadata": {"accounting_entities": {"api_key": "creator"}},
                        }
                    ),
                }
                for row in range(TypeAdapter(int).validate_python(args[0]))
            )
        return await super().query(query, *args)


@pytest.mark.asyncio
async def test_a_flush_starts_no_batch_after_its_drain_time_limit_while_new_deliveries_keep_coming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "2")
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_DRAIN_TIMEOUT_SECONDS", "30")
    ledger: Final = _BusyBacklog("r1", "r2")
    monkeypatch.setattr("litellm.accounting.worker.time", SimpleNamespace(monotonic=lambda: ledger.now))

    await asyncio.wait_for(
        flush_accounting_deliveries(
            DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
            _database_over(ledger),
            ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        ),
        timeout=10,
    )

    assert ledger.fresh_claims == 3, "the batch that crosses the 30 second limit is the last one claimed"
    assert len(ledger.acknowledged) == 3, "every claimed batch was applied and none was cancelled"
    assert ledger.pending == ("r1", "r2"), "retries wait for a flush that has time left"


@pytest.mark.asyncio
async def test_a_batch_still_running_at_the_drain_time_limit_finishes_and_is_charged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_DRAIN_TIMEOUT_SECONDS", "0.05")
    ledger: Final = _Ledger(pending=True, unavailable=False)
    database: Final = _database_over(ledger)
    transaction: Final = database.tx.return_value.__aenter__.return_value
    answer: Final = transaction.query_raw.side_effect

    async def claim_slowly(statement: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if "LiteLLM_SpendLogDelivery" in statement and "FOR UPDATE" in statement:
            await asyncio.sleep(0.2)
        return await answer(statement, *args)

    transaction.query_raw.side_effect = claim_slowly

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        database,
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert (ledger.pending, ledger.spend) == (False, 0.25), "the batch that outran the limit was not rolled back"

