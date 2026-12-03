"""Failed budget reservation cleanup against the Rust spend counter store over a scripted RESP server on a local
socket, once with the ledger off, where the Python counter step settles through ``settle_native_reservation``, and
once with it on, where the Rust counter step settles the reservation itself."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Final

import pytest

import litellm.proxy.proxy_server as ps
from litellm.redis.stores.auth_cache import AuthObject
from tests.unit.proxy.spend_counters_ledger_twin import rust_redis_store
from tests.unit.proxy.spend_tracking.native_budgets_replica import RespRedis, native_budgets_enabled

LEDGER_PATHS: Final = pytest.mark.parametrize(
    "ledger", [pytest.param(False, id="ledger_off"), pytest.param(True, id="ledger_on")]
)


@pytest.fixture
def native_budgets_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    yield from native_budgets_enabled(monkeypatch)


_HELD_KEY_COUNTER: Final = "spend:key:hashed-tok"
_HELD_TEAM_COUNTER: Final = "spend:team:t1"
_HELD_USER_COUNTER: Final = "spend:user:u1"
_UNCHARGED_ENTRY: Final = {"counter_key": "spend:user:elsewhere", "window_reset_at": "2026-11-01T00:00:00"}


class _CachedSpendUserCache:
    """An auth cache whose every cached object carries 10.0 of spend and no budget windows."""

    async def async_get_cache(self, key: str, **_: object) -> Mapping[str, object]:
        return {"spend": 10.0, "budget_limits": []}

    async def async_batch_get_cache(self, keys: list[str], **_: object) -> list[Mapping[str, object]]:
        return [{"spend": 10.0, "budget_limits": []} for _ in keys]

    async def get_team_fields(self, key: AuthObject, fields: Sequence[str] | None = None, **_: object) -> object:
        return {"budget_limits": []}

    async def async_set_cache_pipeline(self, *_: object, **__: object) -> None:
        return None


class _StoredSpendRows:
    async def find_unique(self, where: Mapping[str, object]) -> SimpleNamespace:
        return SimpleNamespace(spend=10.0)


def _prisma_with_stored_spend() -> SimpleNamespace:
    """Every team and user row holds 10.0 of stored spend."""
    rows: Final = _StoredSpendRows()
    return SimpleNamespace(db=SimpleNamespace(litellm_teamtable=rows, litellm_usertable=rows))


def _refusing(command_name: str, counter_key: str) -> Callable[[tuple[str, ...]], bool]:
    return lambda command: command[0].upper() == command_name and command[1:2] == (counter_key,)


def _held_reservation(*entries: Mapping[str, object]) -> dict[str, object]:
    """Every entry holds the reservation's 5.0."""
    return {"reserved_cost": 5.0, "finalized": False, "entries": [dict(entry) for entry in entries]}


RESERVED_COUNTER_DROP_OUTCOMES: Final = (
    pytest.param(frozenset(), 2.0, {_HELD_KEY_COUNTER: 12.0, _HELD_TEAM_COUNTER: 12.0}, id="every_delete_succeeds"),
    pytest.param(
        frozenset({_HELD_KEY_COUNTER, _HELD_TEAM_COUNTER}),
        2.0,
        {_HELD_KEY_COUNTER: 15.0, _HELD_TEAM_COUNTER: 15.0},
        id="every_delete_fails_below_the_hold",
    ),
    pytest.param(
        frozenset({_HELD_KEY_COUNTER}),
        2.0,
        {_HELD_KEY_COUNTER: 15.0, _HELD_TEAM_COUNTER: 12.0},
        id="only_the_key_delete_fails",
    ),
    pytest.param(
        frozenset({_HELD_TEAM_COUNTER}),
        2.0,
        {_HELD_KEY_COUNTER: 12.0, _HELD_TEAM_COUNTER: 15.0},
        id="only_the_team_delete_fails",
    ),
    pytest.param(
        frozenset({_HELD_KEY_COUNTER, _HELD_TEAM_COUNTER}),
        5.0,
        {_HELD_KEY_COUNTER: 15.0, _HELD_TEAM_COUNTER: 15.0},
        id="every_delete_fails_at_the_hold",
    ),
    pytest.param(
        frozenset({_HELD_KEY_COUNTER, _HELD_TEAM_COUNTER}),
        8.0,
        {_HELD_KEY_COUNTER: 18.0, _HELD_TEAM_COUNTER: 18.0},
        id="every_delete_fails_above_the_hold",
    ),
    pytest.param(
        frozenset({_HELD_KEY_COUNTER}),
        8.0,
        {_HELD_KEY_COUNTER: 18.0, _HELD_TEAM_COUNTER: 18.0},
        id="only_the_key_delete_fails_above_the_hold",
    ),
)


@pytest.mark.asyncio
@LEDGER_PATHS
@pytest.mark.parametrize(("refused_deletes", "actual_cost", "expected_counters"), RESERVED_COUNTER_DROP_OUTCOMES)
async def test_failed_reconcile_charges_a_kept_counter_only_what_its_hold_did_not_cover(
    monkeypatch: pytest.MonkeyPatch,
    native_budgets_on: None,
    ledger: bool,
    refused_deletes: frozenset[str],
    actual_cost: float,
    expected_counters: Mapping[str, float],
) -> None:
    """Each counter holds 10.0 of spend plus this request's 5.0 reservation, in Redis and in this worker's memory. The
    settlement refuses the uncharged entry's offset-naive window reset after reading every counter. A dropped counter
    is reseeded from its 10.0 and charged in full. A kept one takes only what its 5.0 hold did not cover, and once Redis
    stops answering reads this worker reads what Redis held for each counter."""
    redis: Final = RespRedis(
        values=dict.fromkeys(expected_counters, 15.0),
        fail_once=[_refusing("DEL", counter_key) for counter_key in sorted(refused_deletes)],
    )
    monkeypatch.setattr(ps, "user_api_key_cache", _CachedSpendUserCache())
    monkeypatch.setattr(ps, "prisma_client", None)
    reservation: Final = _held_reservation(
        {"counter_key": _HELD_KEY_COUNTER}, {"counter_key": _HELD_TEAM_COUNTER}, _UNCHARGED_ENTRY
    )

    with rust_redis_store(monkeypatch, redis) as store:
        store.set_local(_HELD_KEY_COUNTER, 15.0)
        store.set_local(_HELD_TEAM_COUNTER, 15.0)
        await ps.increment_spend_counters(
            token="hashed-tok",
            team_id="t1",
            user_id=None,
            response_cost=actual_cost,
            budget_reservation=reservation,
            windows_from_ledger=ledger,
        )
        redis.failing = frozenset({"GET", "MGET"})
        outage_reads: Final = {
            counter_key: await ps.get_current_spend(counter_key, fallback_spend=0.0)
            for counter_key in expected_counters
        }

    assert redis.values == expected_counters, "a kept counter must take the uncovered cost, and never the whole cost"
    assert reservation["finalized"] is True
    assert outage_reads == expected_counters, "a counter Redis did not drop must keep this worker's copy for an outage"


@pytest.mark.asyncio
@LEDGER_PATHS
async def test_failed_reconcile_charges_a_missing_kept_counter_in_full_when_settlement_failed_before_any_reseed(
    monkeypatch: pytest.MonkeyPatch, native_budgets_on: None, ledger: bool
) -> None:
    """The key counter holds nothing, so no reservation, and the settlement fails before it reseeds anything."""
    redis: Final = RespRedis(values={}, fail_once=[_refusing("DEL", _HELD_KEY_COUNTER)])
    monkeypatch.setattr(ps, "user_api_key_cache", _CachedSpendUserCache())
    monkeypatch.setattr(ps, "prisma_client", None)
    reservation: Final = _held_reservation({"counter_key": _HELD_KEY_COUNTER}, _UNCHARGED_ENTRY)

    with rust_redis_store(monkeypatch, redis):
        await ps.increment_spend_counters(
            token="hashed-tok",
            team_id=None,
            user_id=None,
            response_cost=2.0,
            budget_reservation=reservation,
            windows_from_ledger=ledger,
        )

    assert redis.values == {_HELD_KEY_COUNTER: 12.0}, "a counter no reseed charged must take the cost as before"


@dataclass
class _ChargeReplyLostRedis(RespRedis):
    """Applies the first ``INCRBYFLOAT`` of ``counter`` and answers it with an error, as when the reply is lost after
    Redis already wrote the charge."""

    counter: str = ""
    armed: bool = True

    def answer(self, command: tuple[str, ...]) -> bytes:
        reply: Final = super().answer(command)
        if self.armed and command[0].upper() == "INCRBYFLOAT" and command[1:2] == (self.counter,):
            self.armed = False
            return b"-ERR the reply was lost after the write\r\n"
        return reply


def _user_charge_refused() -> RespRedis:
    return RespRedis(
        values={_HELD_KEY_COUNTER: 15.0},
        failing=frozenset({"DEL"}),
        fail_once=[_refusing("INCRBYFLOAT", _HELD_USER_COUNTER)],
    )


def _user_charge_reply_lost() -> RespRedis:
    return _ChargeReplyLostRedis(
        values={_HELD_KEY_COUNTER: 15.0}, failing=frozenset({"DEL"}), counter=_HELD_USER_COUNTER
    )


@pytest.mark.asyncio
@LEDGER_PATHS
@pytest.mark.parametrize(
    ("scripted_redis", "user_spend"),
    [
        pytest.param(_user_charge_refused, 10.0, id="the_user_charge_is_refused_before_it_is_written"),
        pytest.param(_user_charge_reply_lost, 18.0, id="the_user_charge_is_written_and_its_reply_lost"),
    ],
)
async def test_failed_reseed_charges_each_missing_counter_once_whether_or_not_the_reseed_reached_it(
    monkeypatch: pytest.MonkeyPatch,
    native_budgets_on: None,
    ledger: bool,
    scripted_redis: Callable[[], RespRedis],
    user_spend: float,
) -> None:
    """The key counter holds 10.0 plus the 5.0 reservation. The user and team counters are missing, so the settlement
    reseeds them in that order from their 10.0 stored spend. The user counter's charge fails, so the reseed stops
    before the team counter. Redis refuses every delete, and the request cost 8.0."""
    redis: Final = scripted_redis()
    monkeypatch.setattr(ps, "user_api_key_cache", _CachedSpendUserCache())
    monkeypatch.setattr(ps, "prisma_client", _prisma_with_stored_spend())
    reservation: Final = _held_reservation(
        {"counter_key": _HELD_KEY_COUNTER},
        {"counter_key": _HELD_USER_COUNTER},
        {"counter_key": _HELD_TEAM_COUNTER},
    )

    with rust_redis_store(monkeypatch, redis):
        await ps.increment_spend_counters(
            token="hashed-tok",
            team_id="t1",
            user_id=None,
            response_cost=8.0,
            budget_reservation=reservation,
            windows_from_ledger=ledger,
        )

    assert redis.values == {
        _HELD_KEY_COUNTER: 18.0,
        _HELD_USER_COUNTER: user_spend,
        _HELD_TEAM_COUNTER: 18.0,
    }, "a reseed charge already sent is never sent again, and the counter it never reached is charged as before"
    assert [command[:2] for command in redis.commands if command[:2] == ("INCRBYFLOAT", _HELD_USER_COUNTER)] == [
        ("INCRBYFLOAT", _HELD_USER_COUNTER)
    ], "the user counter's charge goes out exactly once"


@pytest.mark.asyncio
@LEDGER_PATHS
async def test_failed_reconcile_charges_only_the_uncovered_cost_when_reads_fail_but_writes_work(
    monkeypatch: pytest.MonkeyPatch, native_budgets_on: None, ledger: bool
) -> None:
    """Redis refuses every read, so the settlement reads the key counter's 15.0 from this worker's memory, then refuses
    the uncharged entry's window reset. Redis refuses the key counter's delete but takes increments."""
    redis: Final = RespRedis(
        values={_HELD_KEY_COUNTER: 15.0},
        failing=frozenset({"GET", "MGET"}),
        fail_once=[_refusing("DEL", _HELD_KEY_COUNTER)],
    )
    monkeypatch.setattr(ps, "user_api_key_cache", _CachedSpendUserCache())
    monkeypatch.setattr(ps, "prisma_client", None)
    reservation: Final = _held_reservation({"counter_key": _HELD_KEY_COUNTER}, _UNCHARGED_ENTRY)

    with rust_redis_store(monkeypatch, redis) as store:
        store.set_local(_HELD_KEY_COUNTER, 15.0)
        await ps.increment_spend_counters(
            token="hashed-tok",
            team_id=None,
            user_id=None,
            response_cost=8.0,
            budget_reservation=reservation,
            windows_from_ledger=ledger,
        )

    assert redis.values == {_HELD_KEY_COUNTER: 18.0}, "a counter read from memory takes only the uncovered 3.0"
