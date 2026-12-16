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
from litellm.caching.redis_cache import RedisCache
from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter, lock_teams
from litellm.proxy.db.destructive_migrations import destructive_migration_runner
from litellm.proxy._types import Litellm_EntityType, SpendUpdateQueueItem
from litellm.proxy.db.rollup_lock_timeout import ROLLUP_LOCK_TIMEOUT_SQL
from litellm.proxy.rust_forward.mode import SUPERVISED_ENV
from litellm.proxy.spend_tracking.spend_logs_ledger_setting import (
    capture_spend_logs_ledger_setting,
    note_spend_logs_delivery_stored,
)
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
    expired_applied: bool = False

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT EXISTS"):
            return ({"found": self.pending if "'pending'" in query else self.expired_applied},)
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
        if query.startswith("DELETE FROM") and self.expired_applied:
            self.expired_applied = False
            return 1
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
        if "set_config('statement_timeout'" in statement:
            return ({"set_config": args[0]},)
        if statement.startswith("SELECT 1 AS locked") or "AS budget_reset_at" in statement:
            return ()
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
    checks: int = 0

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        self.statements += 1
        self.checks += query.startswith("SELECT EXISTS")
        return await super().query(query, *args)

    def contact(self) -> Literal["none", "check", "drain"]:
        if not self.statements:
            return "none"
        return "check" if self.statements == self.checks else "drain"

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
async def test_a_team_whose_lock_is_held_does_not_hold_back_another_teams_spend_in_the_same_flush(retried: int) -> None:
    ledger: Final = _TeamLedger("held", _lock_timeout(), "held-1", "free-1", retried=retried)
    deferred_before: Final = _deferred_total()

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.pending == {"held-1"}
    assert ledger.spend == {"free-key": 0.25}
    assert ledger.attempts.get("held-1", 0) == 0, "waiting on a team's lock costs no attempt"
    assert "held-1" in ledger.deferred
    assert ledger.errors == {"held-1": "LockTimeout"}
    assert _deferred_total() == deferred_before + 1


@pytest.mark.asyncio
async def test_a_batch_whose_transaction_expires_is_not_split_by_team_and_every_delivery_in_it_is_charged_an_attempt() -> (
    None
):
    ledger: Final = _TeamLedger(
        "held", TransactionExpiredError("Transaction already closed: the timeout was 60000 ms"), "held-1", "free-1"
    )

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert ledger.pending == {"held-1", "free-1"}
    assert ledger.spend == {}
    assert ledger.attempts == {"held-1": 1, "free-1": 1}
    assert ledger.deferred == frozenset()
    assert ledger.errors == {"held-1": "TransactionExpiredError", "free-1": "TransactionExpiredError"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held_team", "locked_key", "retried", "waiting", "team_lock_waits"),
    [
        ("team", None, 8, {"team-a-1", "team-b-1", "team-a-2"}, 1),
        (None, "team-b-key", 8, {"team-a-1", "team-b-1", "team-a-2"}, 1),
        (None, "team-b-key", 0, {"team-a-1", "team-b-1", "team-a-2"}, 1),
    ],
    ids=["the-teams-lock", "one-key-row-on-retries", "one-key-row-on-new-rows"],
)
async def test_a_lock_timeout_holds_back_the_whole_batch_of_one_team_at_the_same_attempt(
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
async def test_a_connection_lost_partway_through_a_split_keeps_the_teams_that_already_committed() -> None:
    ledger: Final = _TeamLedger("held", _lock_timeout(), "free-1", "held-1", "lost-1", lost_team="lost")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger))

    result: Final = await repository.apply_pending(_lock_teams, retry_only=False, lock_group=_team_of)

    assert (result.applied, result.deferred) == (1, 2)
    assert result.committed == (("free-1",),)
    assert ledger.pending == {"held-1", "lost-1"}
    assert (ledger.deferred, ledger.attempts) == ({"held-1"}, {})


class _RetryLedger:
    """Retried deliveries, all due, claimed in the given order."""

    def __init__(self, *delivery_ids: str) -> None:
        self.order = delivery_ids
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
            used_up: Final = frozenset(
                delivery_id
                for delivery_id in failed
                if self.attempts[delivery_id] >= TypeAdapter(int).validate_python(args[2])
            )
            self.parked = self.parked | used_up
            self.pending = self.pending - used_up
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
    "error",
    [
        RuntimeError("the apply callback failed for one delivery"),
        TransactionExpiredError("Transaction already closed: the timeout was 60000 ms"),
        ConnectionError("database connection lost"),
        ValueError("Invalid projected destination"),
    ],
    ids=["callback-runtime-error", "transaction-expired", "connection-lost", "rejected-row"],
)
async def test_a_failed_batch_of_retries_is_retried_whole_and_parks_whole_once_its_attempts_are_used_up(
    error: Exception,
) -> None:
    ledger: Final = _RetryLedger("r1", "r2", "r3")
    repository: Final = AccountingDeliveryRepository(_database_over(ledger), clock=lambda: 0.0)

    first: Final = await repository.apply_pending(
        _raising_for("r2", error), retry_only=True, max_attempts=3, retry_batch_size=3
    )

    assert (first.applied, first.failed, first.parked, first.committed) == (0, 3, (), ())
    assert ledger.retaken == (), "a failed batch is not split or retried a delivery at a time"
    assert ledger.attempts == {"r1": 2, "r2": 2, "r3": 2}
    assert ledger.pending == {"r1", "r2", "r3"}

    ledger.backed_off = frozenset()
    last: Final = await repository.apply_pending(
        _raising_for("r2", error), retry_only=True, max_attempts=3, retry_batch_size=3
    )

    assert (last.applied, last.failed, last.parked) == (0, 3, ("r1", "r2", "r3"))
    assert ledger.parked == {"r1", "r2", "r3"}, "every delivery of the batch parks, whatever failed it"
    assert ledger.pending == frozenset()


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
@pytest.mark.parametrize(
    ("pending", "expired_applied"), [(True, False), (False, True), (False, False)], ids=["due", "expired", "neither"]
)
async def test_a_flush_only_when_needed_applies_what_is_due_deletes_what_is_past_retention_or_sends_only_the_check(
    pending: bool, expired_applied: bool
) -> None:
    ledger: Final = _CountedLedger(pending=pending, unavailable=False, expired_applied=expired_applied)

    await flush_accounting_deliveries(
        DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
        _database_over(ledger),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        only_when_needed=True,
    )

    assert (ledger.pending, ledger.expired_applied, ledger.spend) == (False, False, 0.25 if pending else 0.0)
    assert ledger.contact() == ("drain" if pending or expired_applied else "check")


@dataclass
class _Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.asyncio
async def test_a_flush_only_when_needed_looks_for_due_deliveries_each_time_and_for_expired_applied_rows_hourly() -> None:
    clock: Final = _Clock()
    writer: Final = DBSpendUpdateWriter(accounting_clock=clock)
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())

    async def flush_at(seconds: float, *, pending: bool, expired_applied: bool) -> _CountedLedger:
        clock.now = seconds
        ledger: Final = _CountedLedger(pending=pending, unavailable=False, expired_applied=expired_applied)
        await flush_accounting_deliveries(writer, _database_over(ledger), logger, only_when_needed=True)
        return ledger

    first: Final = await flush_at(0, pending=False, expired_applied=True)
    within_the_hour: Final = await flush_at(3599, pending=False, expired_applied=True)
    due_within_the_hour: Final = await flush_at(3599, pending=True, expired_applied=False)
    an_hour_later: Final = await flush_at(3600, pending=False, expired_applied=True)

    assert (first.expired_applied, within_the_hour.expired_applied, an_hour_later.expired_applied) == (
        False,
        True,
        False,
    ), "applied rows past retention are looked for on the first flush and then once an hour"
    assert within_the_hour.contact() == "check"
    assert (due_within_the_hour.pending, due_within_the_hour.spend) == (False, 0.25)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("startup", "live", "on_shutdown", "pending", "applied", "contact"),
    [
        ({}, {}, False, True, True, "drain"),
        ({}, {}, True, True, False, "none"),
        ({"use_spend_logs_ledger": True}, {"use_spend_logs_ledger": True}, True, True, True, "drain"),
        ({}, {}, False, False, False, "check"),
        ({"use_spend_logs_ledger": False}, {"use_spend_logs_ledger": False}, False, True, False, "none"),
        ({}, {"use_spend_logs_ledger": False}, False, True, False, "none"),
        ({"use_spend_logs_ledger": "false"}, {"use_spend_logs_ledger": "false"}, False, True, False, "none"),
        ({}, {"use_spend_logs_ledger": True}, False, True, True, "drain"),
    ],
    ids=[
        "unset",
        "unset-shutting-down",
        "true-shutting-down",
        "unset-nothing-due",
        "false",
        "false-saved-after-startup",
        "false-quoted",
        "true-saved-after-startup",
    ],
)
async def test_a_pod_applies_a_delivery_an_earlier_release_left_unless_the_setting_is_false_or_it_is_shutting_down(
    monkeypatch: pytest.MonkeyPatch,
    startup: dict[str, object],
    live: dict[str, object],
    on_shutdown: bool,
    pending: bool,
    applied: bool,
    contact: Literal["none", "check", "drain"],
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.delenv(SUPERVISED_ENV, raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", live)
    note_spend_logs_delivery_stored()()
    forget_startup_setting: Final = capture_spend_logs_ledger_setting(startup)
    ledger: Final = _CountedLedger(pending=pending, unavailable=False)

    try:
        await DBSpendUpdateWriter(accounting_clock=lambda: 0.0).db_update_spend_transaction_handler(
            _database_over(ledger), 0, ProxyLogging(user_api_key_cache=UserApiKeyCache()), on_shutdown=on_shutdown
        )
    finally:
        forget_startup_setting()

    assert (ledger.pending, ledger.spend, ledger.contact()) == (
        pending and not applied,
        0.25 if applied else 0.0,
        contact,
    ), f"sent the database {ledger.statements} statements"


@dataclass
class _ChargeOrderLedger(_Ledger):
    charges: tuple[float, ...] = ()

    def update_key(self, *, where: object, data: object) -> None:
        before: Final = self.spend
        super().update_key(where=where, data=data)
        self.charges = (*self.charges, self.spend - before)


@pytest.mark.asyncio
async def test_a_pod_with_the_ledger_setting_unset_saves_its_own_spend_before_it_applies_a_delivery_left_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.delenv(SUPERVISED_ENV, raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    note_spend_logs_delivery_stored()()
    capture_spend_logs_ledger_setting({})()
    ledger: Final = _ChargeOrderLedger(pending=True, unavailable=False)
    database: Final = _database_over(ledger)
    database.db = MagicMock(tx=MagicMock(return_value=database.tx.return_value))
    writer: Final = DBSpendUpdateWriter(accounting_clock=lambda: 0.0)
    await writer.spend_update_queue.add_update(
        SpendUpdateQueueItem(entity_type=Litellm_EntityType.KEY, entity_id="creator", response_cost=0.5)
    )

    await writer.db_update_spend_transaction_handler(database, 0, ProxyLogging(user_api_key_cache=UserApiKeyCache()))

    assert ledger.charges == (0.5, 0.25), "the pod's own request is charged before the delivery another pod left"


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
    """Due retries behind new deliveries that never run out, where every claim of new deliveries takes a set time."""

    def __init__(self, seconds_per_claim: float, *delivery_ids: str) -> None:
        super().__init__(*delivery_ids)
        self.seconds_per_claim = seconds_per_claim
        self.now = 0.0
        self.fresh_claims = 0

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts, accounting_payload") and "attempts > 0" not in query:
            self.now += self.seconds_per_claim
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


class _HungBacklog(_RetryBacklog):
    """New deliveries whose claim never returns, and a record of every statement that reached the database."""

    def __init__(self) -> None:
        super().__init__()
        self.executed: tuple[str, ...] = ()
        self.cancelled = False

    async def query(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if query.startswith("SELECT delivery_id, attempts, accounting_payload"):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return await super().query(query, *args)

    async def execute(self, query: str, *args: object) -> int:
        self.executed = (*self.executed, query)
        return await super().execute(query, *args)


@pytest.mark.asyncio
async def test_a_flush_that_hangs_is_cancelled_a_margin_before_its_drain_lock_expires_and_gives_the_lock_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.accounting.worker._HARD_STOP_MARGIN_SECONDS", 59.8)
    ledger: Final = _HungBacklog()

    await asyncio.wait_for(
        flush_accounting_deliveries(
            DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
            _database_over(ledger),
            ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        ),
        timeout=4,
    )

    assert ledger.cancelled, "the hung batch was cancelled 59.8 seconds before the 60 second lock ends"
    assert any('"LiteLLM_CronJob"' in statement for statement in ledger.executed), "the drain lock is given back"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seconds_per_claim", "fresh_claims", "retried", "left"),
    [(9.0, 3, (("r1", "r2"), ("r3",)), ()), (16.0, 2, (("r1", "r2"),), ("r3",))],
    ids=["new-deliveries-stop-at-27-seconds", "new-deliveries-run-past-the-limit"],
)
async def test_a_flush_that_new_deliveries_fill_keeps_its_last_seconds_for_retries_and_always_runs_one_batch_of_them(
    monkeypatch: pytest.MonkeyPatch,
    seconds_per_claim: float,
    fresh_claims: int,
    retried: tuple[tuple[str, ...], ...],
    left: tuple[str, ...],
) -> None:
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "2")
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_DRAIN_TIMEOUT_SECONDS", "30")
    ledger: Final = _BusyBacklog(seconds_per_claim, "r1", "r2", "r3")
    monkeypatch.setattr("litellm.accounting.worker.time", SimpleNamespace(monotonic=lambda: ledger.now))

    await asyncio.wait_for(
        flush_accounting_deliveries(
            DBSpendUpdateWriter(accounting_clock=lambda: 0.0),
            _database_over(ledger),
            ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        ),
        timeout=10,
    )

    assert ledger.fresh_claims == fresh_claims, "new deliveries stop being claimed 5 seconds before the 30 second limit"
    assert ledger.acknowledged[fresh_claims:] == retried, "one batch of retries runs even past the limit, and no more"
    assert len(ledger.acknowledged) == fresh_claims + len(retried), "every claimed batch was applied, none cancelled"
    assert ledger.pending == left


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
