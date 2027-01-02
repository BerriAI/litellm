"""The live ``litellm.model_cost`` table, every write to it, and its version."""

from __future__ import annotations

import pickle
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import Executor, Future, wait
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from itertools import chain, count
from typing import Final, Generic, ParamSpec, TypeVar

from pydantic import TypeAdapter

from litellm.constants import (
    DEFAULT_MAX_LRU_CACHE_SIZE,
    FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS,
    RUNTIME_MODEL_INFO_LATE_ANSWER_MAX_RUNNING,
    RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE,
)

P = ParamSpec("P")
R = TypeVar("R")
Info = TypeVar("Info")


class AliasedCostEntry(dict[str, object]):
    """A ``litellm.model_cost`` row, the one object every alias name of a model is served under."""

    __slots__ = ("names", "registered_fields")

    def __init__(
        self, entry: Mapping[str, object], names: tuple[str, ...], registered_fields: frozenset[str] = frozenset()
    ) -> None:
        super().__init__(entry)
        self.names: tuple[str, ...] = names
        self.registered_fields: frozenset[str] = registered_fields


@dataclass(frozen=True, slots=True)
class ModelCostVersion:
    table: int
    size: int
    writes: int


class _Writes:
    __slots__ = ("_lock", "count")

    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self.count: int = 0

    def record(self) -> None:
        with self._lock:
            self.count += 1


_WRITES: Final = _Writes()


def model_cost_version(*, apply_due_prices: bool = True) -> ModelCostVersion:
    import litellm

    table: Final = litellm.model_cost
    if apply_due_prices:
        _apply_scheduled_pricing(table)  # pyright: ignore[reportUnknownArgumentType]  # litellm.model_cost is an untyped dict
    return ModelCostVersion(table=id(table), size=len(table), writes=_WRITES.count)


SCHEDULED_PRICING: Final = "scheduled_pricing"
_SCHEDULE_CHECK_SECONDS: Final = 3600
_NOT_A_PRICE: Final = frozenset({"effective_at", "source"})
_SCHEDULE: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_RATE_BLOCK: Final = TypeAdapter(Mapping[object, object])
_TIER_ROWS: Final = TypeAdapter(list[object])


class _ScheduleCheck:
    """The hour and table version ``scheduled_pricing`` was last applied at."""

    __slots__ = ("checked", "listeners", "lock")

    def __init__(self) -> None:
        self.checked: tuple[int, int, int, int] | None = None
        self.listeners: tuple[weakref.WeakMethod[Callable[[], None]], ...] = ()
        self.lock: Final = threading.Lock()


_SCHEDULE_CHECK: Final = _ScheduleCheck()


def when_scheduled_prices_move(drop_cached_prices: Callable[[], None]) -> None:
    """Calls the bound method ``drop_cached_prices`` each time a scheduled price moves, while its owner is alive. It
    runs inside that move's lock, so it reads the version with ``model_cost_version(apply_due_prices=False)``."""
    with _SCHEDULE_CHECK.lock:
        _SCHEDULE_CHECK.listeners = (*_SCHEDULE_CHECK.listeners, weakref.WeakMethod(drop_cached_prices))


def _is_a_bare_date(written: str) -> bool:
    try:
        date.fromisoformat(written)
    except ValueError:
        return False
    return True


def _effective_at(written: object) -> datetime | None:
    if not isinstance(written, str):
        return None
    try:
        moment: Final = datetime.fromisoformat(written.replace("Z", "+00:00"))
    except ValueError:
        return None
    if _is_a_bare_date(written):
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _due_prices(row: Mapping[str, object], now: datetime) -> Mapping[str, object]:
    """The prices of every ``scheduled_pricing`` entry at or before ``now`` that ``row`` does not carry yet, a later
    entry over an earlier one. ``None`` removes the price. A price ``register_model`` wrote stays unless it
    registered the schedule too."""
    schedule: Final = row.get(SCHEDULED_PRICING)
    if not isinstance(schedule, list):
        return {}
    registered: Final = row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset[str]()
    protected: Final = registered if SCHEDULED_PRICING not in registered else frozenset[str]()
    kept: Final = _NOT_A_PRICE | protected
    entries: Final = _SCHEDULE.validate_python([entry for entry in schedule if isinstance(entry, Mapping)])  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
    dated: Final = tuple((_effective_at(entry.get("effective_at")), entry) for entry in entries)
    due: Final = sorted(
        ((moment, entry) for moment, entry in dated if moment is not None and moment <= now),
        key=lambda pair: pair[0],
    )
    prices: Final = dict(chain.from_iterable(entry.items() for _, entry in due))
    scheduled_prices: Final = {name: value for name, value in prices.items() if name not in kept}
    if not protected or not scheduled_prices:
        return {name: value for name, value in scheduled_prices.items() if _differs(row, name, value)}

    from litellm.utils import without_overridden_price_variants

    overrides: Final = {name: row.get(name) for name in protected}
    updates: Final = without_overridden_price_variants(scheduled_prices, overrides, preserve_scheduled_precedence=True)
    # A masked variant may already be live if the flat rate was registered after the switch.
    return {name: value for name in scheduled_prices if _differs(row, name, value := updates.get(name))}


def priced_as_of(row: Mapping[str, object], now: datetime) -> Mapping[str, object]:
    """``row`` with the ``scheduled_pricing`` prices due at ``now`` moved onto it, as the live table bills them."""
    due: Final = _due_prices(row, now)
    if not due:
        return row
    return {
        **{name: value for name, value in row.items() if name not in due},
        **{name: value for name, value in due.items() if value is not None},
    }


def _differs(row: Mapping[str, object], name: str, value: object) -> bool:
    if value is None:
        return name in row
    current: Final = row.get(name)
    if current != value:
        return True
    if name == "off_peak_pricing":
        return _rate_block_changes_billability(current, value)
    if name == "tiered_pricing" and isinstance(current, list) and isinstance(value, list):
        return any(
            _rate_block_changes_billability(old, new)
            for old, new in zip(_TIER_ROWS.validate_python(current), _TIER_ROWS.validate_python(value))
        )
    return False


def _rate_block_changes_billability(current: object, value: object) -> bool:
    if not isinstance(current, Mapping) or not isinstance(value, Mapping):
        return False
    # Python equates False and True with 0 and 1, but billing rejects boolean rates.
    old_rates: Final = _RATE_BLOCK.validate_python(current)
    new_rates: Final = _RATE_BLOCK.validate_python(value)
    return any(isinstance(rate, bool) != isinstance(new_rates.get(key), bool) for key, rate in old_rates.items())


def _apply_scheduled_pricing(table: Mapping[str, object]) -> None:
    """Once per UTC hour and per table write, moves every due ``scheduled_pricing`` price onto its row."""
    seconds: Final = time.time()
    hour: Final = int(seconds // _SCHEDULE_CHECK_SECONDS)
    if _SCHEDULE_CHECK.checked == (hour, id(table), len(table), _WRITES.count):
        return
    with _SCHEDULE_CHECK.lock:
        size: Final = len(table)
        writes: Final = _WRITES.count
        if _SCHEDULE_CHECK.checked == (hour, id(table), size, writes):
            return
        now: Final = datetime.fromtimestamp(seconds, timezone.utc)
        scheduled: Final = {  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
            id(row): row  # pyright: ignore[reportUnknownArgumentType]  # a row is untyped JSON
            for row in tuple(table.values())
            if isinstance(row, dict) and SCHEDULED_PRICING in row
        }
        moved: Final = tuple((row, prices) for row in scheduled.values() if (prices := _due_prices(row, now)))  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # a row is untyped JSON
        for row, prices in moved:  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
            row.update({name: value for name, value in prices.items() if value is not None})  # pyright: ignore[reportUnknownMemberType]  # a row is untyped JSON
            for name in (name for name, value in prices.items() if value is None):
                del row[name]
        alive: Final = tuple(
            (listener, drop) for listener in _SCHEDULE_CHECK.listeners if (drop := listener()) is not None
        )
        _SCHEDULE_CHECK.listeners = tuple(listener for listener, _ in alive)
        if moved:
            _WRITES.record()
            for _, drop_cached_prices in alive:
                drop_cached_prices()
        # A write that lands during this scan leaves the live version past this one, so the next lookup scans again.
        _SCHEDULE_CHECK.checked = (hour, id(table), size, writes + (1 if moved else 0))


class ScheduleCheckedCache(Generic[P, R, Info]):
    """An ``lru_cache`` outside the table version that applies due ``scheduled_pricing`` before it answers."""

    __slots__ = ("cache_clear", "cache_info", "cached")

    def __init__(self, cached: Callable[P, R], cache_clear: Callable[[], None], cache_info: Callable[[], Info]) -> None:
        self.cached: Final = cached
        self.cache_clear: Final = cache_clear
        self.cache_info: Final = cache_info

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
        _ = model_cost_version()
        return self.cached(*args, **kwargs)


def publish(table: dict[str, object]) -> None:
    """Makes ``table`` the live ``litellm.model_cost``."""
    import litellm

    litellm.model_cost = table
    _WRITES.record()


def write(rows: dict[str, object], written: Mapping[str, object]) -> None:
    """Writes one registration's rows into ``rows``, the published table."""
    rows.update(written)
    _WRITES.record()


def changed_in_place() -> None:
    """Moves the version and drops the name index after an in-place edit of ``litellm.model_cost``."""
    from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs

    model_cost_inputs.invalidate()
    _WRITES.record()


@dataclass(frozen=True, slots=True)
class FailedLookup(Generic[R]):
    """The default a failed lookup answered with, which ``VersionCached`` keeps for
    ``FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS`` after the failure, so the lookup is sent again at most that often."""

    value: R


@dataclass(frozen=True, slots=True)
class _Failure(Generic[R]):
    value: R
    failed_at: float
    late_answers: int


class LookupUnanswered(Exception):
    """A lookup that is still running after its caller's wait ended."""


_LATE_ANSWERS: Final = _Writes()
_CACHE_CLEARS: Final = _Writes()


class _LateAnswerThreads(Executor):
    """Runs each lookup on its own daemon thread, so a server that never answers holds back no other lookup and
    no interpreter exit. ``submit`` raises ``RuntimeError`` while ``max_running`` lookups are unanswered."""

    __slots__ = ("_free",)

    def __init__(self, max_running: int) -> None:
        self._free: Final = threading.BoundedSemaphore(max_running)

    def submit(
        self,
        fn: Callable[P, R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,  # kwargs-ok: overrides Executor.submit, which takes them
    ) -> Future[R]:
        if not self._free.acquire(blocking=False):
            raise RuntimeError("too many model info lookups are unanswered")
        answer: Final = Future[R]()

        def run() -> None:
            try:
                answer.set_result(fn(*args, **kwargs))
            except BaseException as error:  # noqa: BLE001  # the caller reads it from the future
                answer.set_exception(error)
            finally:
                self._free.release()

        try:
            threading.Thread(target=run, name="litellm-late-model-info", daemon=True).start()
        except BaseException:
            self._free.release()
            raise
        return answer


_LATE_ANSWER_POOL: Final = _LateAnswerThreads(RUNTIME_MODEL_INFO_LATE_ANSWER_MAX_RUNNING)


class AnsweredLate(Generic[R]):
    """Runs one lookup per key on ``executor`` and returns its result when that arrives within ``wait_seconds``.
    A slower lookup raises ``LookupUnanswered`` and keeps running. When it then succeeds, its result answers the
    key's next call and ``VersionCached`` stops serving the failures it remembers. A ``VersionCached.cache_clear``
    drops every lookup sent before it. A lookup ``executor`` refuses raises ``LookupUnanswered`` without running."""

    __slots__ = ("_executor", "_lock", "_maxsize", "_sent", "_wait_seconds")

    def __init__(
        self,
        wait_seconds: float,
        executor: Executor = _LATE_ANSWER_POOL,
        maxsize: int = RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE,
    ) -> None:
        self._wait_seconds: Final = wait_seconds
        self._executor: Final = executor
        self._maxsize: Final = maxsize
        self._lock: Final = threading.Lock()
        self._sent: Final = OrderedDict[Hashable, Future[R]]()

    def result(self, key: Hashable, send: Callable[[], R]) -> R:
        current: Final = (_CACHE_CLEARS.count, key)
        with self._lock:
            try:
                sent: Final = self._sent.get(current) or self._executor.submit(send)
            except RuntimeError:
                raise LookupUnanswered from None
            self._sent[current] = sent
            if len(self._sent) > self._maxsize:
                self._sent.popitem(last=False)
        wait((sent,), timeout=self._wait_seconds)
        if not sent.done():
            sent.add_done_callback(lambda answered: self._answered_late(current, answered))
            raise LookupUnanswered
        self._forget(current, sent)
        return sent.result()

    def _answered_late(self, key: Hashable, answered: Future[R]) -> None:
        if answered.exception() is None and not isinstance(answered.result(), FailedLookup):
            _LATE_ANSWERS.record()
        else:
            self._forget(key, answered)

    def _forget(self, key: Hashable, sent: Future[R]) -> None:
        with self._lock:
            if self._sent.get(key) is sent:
                del self._sent[key]


_REFRESH_POOL: Final = _LateAnswerThreads(RUNTIME_MODEL_INFO_LATE_ANSWER_MAX_RUNNING)


@dataclass(slots=True)
class _Build(Generic[R]):
    number: int
    built_at: float
    replacing: bool = False
    replacement: tuple[R] | None = None


class _Builds(Generic[R]):
    """Answers each key with the result ``kept`` returns until that is ``refreshed_every`` seconds old. From then
    it keeps answering with what it has while one ``_REFRESH_POOL`` thread runs ``fresh``, whose result answers the
    key once it returns. A ``fresh`` that raises, or that the pool refuses, leaves the key's answer as it was.
    ``kept`` is called with a number no other key or earlier state of this key was given, so a key this dropped as
    the least recently used of ``maxsize`` is answered from the server again, never by a result ``kept`` cached
    before the key was refreshed."""

    __slots__ = ("_builds", "_lock", "_maxsize", "_numbers", "_refreshed_every")

    def __init__(self, refreshed_every: float | None, maxsize: int) -> None:
        self._refreshed_every: Final = refreshed_every
        self._maxsize: Final = maxsize
        self._builds: Final = OrderedDict[Hashable, _Build[R]]()
        self._numbers: Final = count(1)
        self._lock: Final = threading.Lock()

    def answer(self, key: Hashable, kept: Callable[[int], R], fresh: Callable[[], R]) -> R:
        if not self._refreshed_every:
            return kept(0)
        with self._lock:
            build: Final = self._builds.get(key) or _Build(next(self._numbers), time.monotonic())
            self._builds[key] = build
            self._builds.move_to_end(key)
            if len(self._builds) > self._maxsize:
                _ = self._builds.popitem(last=False)
            replacement: Final = build.replacement
            due: Final = not build.replacing and time.monotonic() - build.built_at >= self._refreshed_every
            if due:
                build.replacing = True

        def replace() -> None:
            try:
                replaced: Final = fresh()
                with self._lock:
                    build.replacement = (replaced,)
            finally:
                with self._lock:
                    build.replacing = False
                    build.built_at = time.monotonic()

        if due:
            try:
                _ = _REFRESH_POOL.submit(replace)
            except RuntimeError:
                with self._lock:
                    build.replacing = False
        return kept(build.number) if replacement is None else replacement[0]

    def forget(self, key: Hashable) -> None:
        with self._lock:
            _ = self._builds.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._builds.clear()


class VersionCached(Generic[P, R]):
    """Decorates ``function`` with a ``maxsize`` ``lru_cache`` keyed on the ``litellm.model_cost`` version each call
    read, and exposes that cache's ``cache_clear`` and ``cache_info``. A result ``function`` wraps in ``FailedLookup`` is returned
    unwrapped and kept for ``FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS`` after the call that failed returned, or until
    an ``AnsweredLate`` lookup is answered. ``row_key`` names the table row a result was built from, read once when
    the result is built, and a cached result whose row was edited in place since has this cache's results rebuilt.
    ``refreshed_every`` is for results that also read a server. A result older than that many seconds still answers
    its callers while one ``_REFRESH_POOL`` thread builds its replacement, so only a key's first call waits on the
    server."""

    __slots__ = ("_call", "cache_clear", "cache_info")

    def __init__(
        self,
        function: Callable[P, R | FailedLookup[R]],
        maxsize: int = DEFAULT_MAX_LRU_CACHE_SIZE,
        row_key: Callable[[R], str] | None = None,
        refreshed_every: float | None = None,
    ) -> None:
        clears: Final = _Writes()

        class Failed(Exception):
            def __init__(self, value: R) -> None:
                super().__init__()
                self.value: Final = value

        def at(
            _generation: int,
            _build: int,
            _version: ModelCostVersion,
            *args: P.args,
            **kwargs: P.kwargs,  # kwargs-ok: forwards a ParamSpec unchanged
        ) -> tuple[R, tuple[str, int] | None]:
            result: Final = function(*args, **kwargs)
            if isinstance(result, FailedLookup):
                raise Failed(result.value)
            if row_key is None:
                return result, None
            key: Final = row_key(result)
            return result, (key, row_fingerprint(key))

        lasting: Final = lru_cache(maxsize=maxsize)(at)
        failures: Final = OrderedDict[Hashable, _Failure[R]]()

        builds: Final = _Builds[tuple[R, tuple[str, int] | None]](refreshed_every, maxsize)

        def call(*args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
            version: Final = model_cost_version()
            late_answers: Final = _LATE_ANSWERS.count
            named: Final = tuple(sorted(kwargs.items()))
            key: Final = (clears.count, version, args, named)
            recent: Final = failures.get(key)
            if (
                recent is not None
                and recent.late_answers == late_answers
                and time.monotonic() - recent.failed_at < FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS
            ):
                return recent.value

            def answer(
                at_key: tuple[int, ModelCostVersion, tuple[object, ...], tuple[tuple[str, object], ...]],
            ) -> tuple[R, tuple[str, int] | None]:
                return builds.answer(
                    at_key,
                    lambda build: lasting(at_key[0], build, version, *args, **kwargs),
                    lambda: at(at_key[0], 0, version, *args, **kwargs),
                )

            try:
                result, read = answer(key)
                if read is None or row_fingerprint(read[0]) == read[1]:
                    return result
                clears.record()
                return answer((clears.count, version, args, named))[0]
            except Failed as failed:
                builds.forget(key)
                failures.pop(key, None)
                failures[key] = _Failure(failed.value, time.monotonic(), late_answers)
                if len(failures) > maxsize:
                    failures.popitem(last=False)
                return failed.value

        def cache_clear() -> None:
            clears.record()
            _CACHE_CLEARS.record()
            lasting.cache_clear()
            failures.clear()
            builds.clear()

        self._call: Final = call
        self.cache_clear: Final = cache_clear
        self.cache_info: Final = lasting.cache_info

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
        return self._call(*args, **kwargs)


@dataclass(frozen=True, slots=True)
class Landing:
    key: str
    base: Mapping[str, object]
    matched_builtin: bool


def row_fingerprint(key: str) -> int:
    """Changes when the ``litellm.model_cost`` row at ``key`` is edited in place."""
    row: Final = published().get(key)
    with suppress(Exception):
        return hash(pickle.dumps(row, pickle.HIGHEST_PROTOCOL))
    return hash(repr(row))


def published() -> dict[str, object]:
    """The table published as ``litellm.model_cost`` now."""
    import litellm

    return litellm.model_cost
