import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Final, TypeAlias, TypeVar

from litellm._logging import verbose_logger
from litellm.constants import WEBSOCKET_TURN_LOGGING_WAIT_SECONDS

_T = TypeVar("_T")

GiveBack: TypeAlias = Callable[[], Awaitable[None]]


class SocketLogging:
    """The logging a WebSocket's turns started, so its close and its next turn's token reservation wait until the
    limiters settled its finished turns, and the turn reservations no log claimed, given back once none can."""

    def __init__(self, wait_seconds: float = WEBSOCKET_TURN_LOGGING_WAIT_SECONDS) -> None:
        self._wait_seconds: Final = wait_seconds
        self._pending: tuple[asyncio.Future[None], ...] = ()
        self._held: Mapping[str, GiveBack] = MappingProxyType({})
        self._kept: frozenset[str] = frozenset()

    def tracked(self, coroutine: Coroutine[object, object, _T]) -> Coroutine[object, object, _T]:
        settled: Final[asyncio.Future[None]] = asyncio.get_running_loop().create_future()
        self._pending = (*(pending for pending in self._pending if not pending.done()), settled)
        return _settle_when_done(coroutine, settled)

    def hold(self, reservation_id: str, give_back: GiveBack) -> None:
        self._held = MappingProxyType({**self._held, reservation_id: give_back})

    def forget(self, reservation_ids: Iterable[object]) -> tuple[GiveBack, ...]:
        forgotten: Final = frozenset(held_id for held_id in reservation_ids if isinstance(held_id, str))
        give_backs: Final = tuple(give_back for held_id, give_back in self._held.items() if held_id in forgotten)
        self._held = MappingProxyType(
            {held_id: give_back for held_id, give_back in self._held.items() if held_id not in forgotten}
        )
        return give_backs

    def keep(self, reservation_ids: Iterable[object]) -> None:
        kept: Final = frozenset(held_id for held_id in reservation_ids if isinstance(held_id, str))
        _ = self.forget(kept)
        self._kept = self._kept | kept

    def claim(self, reservation_id: str) -> bool:
        _ = self.forget((reservation_id,))
        return reservation_id not in self._kept

    async def finished(self) -> bool:
        unfinished: Final = await self._still_running_after_wait()
        if unfinished:
            verbose_logger.warning(
                "%d WebSocket turn logging tasks were still running after %ss, so the socket keeps its token "
                "reservation until its window ends",
                unfinished,
                self._wait_seconds,
            )
        return not unfinished

    async def earlier_turns_settled(self) -> None:
        unfinished: Final = await self._still_running_after_wait()
        if unfinished:
            verbose_logger.warning(
                "%d WebSocket turn logging tasks were still running after %ss, so the next turn is checked while "
                "their token reservations are still held",
                unfinished,
                self._wait_seconds,
            )

    async def give_back_unclaimed(self) -> None:
        unfinished: Final = await self._still_running_after_wait()
        if unfinished and self._held:
            verbose_logger.warning(
                "%d WebSocket turn logging tasks were still running after %ss, so %d turn token reservations are "
                "kept until their window ends",
                unfinished,
                self._wait_seconds,
                len(self._held),
            )
            return
        await _given_back(self.forget(tuple(self._held)))

    async def _still_running_after_wait(self) -> int:
        pending: Final = tuple(settled for settled in self._pending if not settled.done())
        if not pending:
            return 0
        _, unfinished = await asyncio.wait(pending, timeout=self._wait_seconds)
        return len(unfinished)


_settling: Final[ContextVar[asyncio.Future[None] | None]] = ContextVar("socket_turn_settling", default=None)


async def _settle_when_done(coroutine: Coroutine[object, object, _T], settled: asyncio.Future[None]) -> _T:
    token: Final = _settling.set(settled)
    try:
        return await coroutine
    finally:
        _settling.reset(token)
        if not settled.done():
            settled.set_result(None)


async def _given_back(give_backs: Iterable[GiveBack]) -> None:
    for give_back in give_backs:
        try:
            await give_back()
        except Exception as e:  # noqa: BLE001  # one failed give-back must not keep the others' tokens held
            verbose_logger.exception("WebSocket turn token reservation give-back failed: %s", e)


_socket_logging: Final[ContextVar[SocketLogging | None]] = ContextVar("socket_logging", default=None)


@contextmanager
def collect_socket_logging(
    wait_seconds: float = WEBSOCKET_TURN_LOGGING_WAIT_SECONDS,
) -> Generator[SocketLogging, None, None]:
    socket_logging: Final = SocketLogging(wait_seconds)
    token: Final = _socket_logging.set(socket_logging)
    try:
        yield socket_logging
    finally:
        _socket_logging.reset(token)


def track_socket_logging(coroutine: Coroutine[object, object, _T]) -> Coroutine[object, object, _T]:
    socket_logging: Final = _socket_logging.get()
    if socket_logging is None or _settling.get() is not None:
        return coroutine
    return socket_logging.tracked(coroutine)


def settles_socket_turn() -> bool:
    settling: Final = _settling.get()
    return settling is not None and not settling.done()


def socket_turn_settled() -> None:
    settling: Final = _settling.get()
    if settling is not None and not settling.done():
        settling.set_result(None)


async def wait_for_earlier_socket_turns_settled() -> None:
    socket_logging: Final = _socket_logging.get()
    if socket_logging is not None:
        await socket_logging.earlier_turns_settled()


def register_turn_give_back(reservation_id: str, give_back: GiveBack) -> None:
    socket_logging: Final = _socket_logging.get()
    if socket_logging is not None:
        socket_logging.hold(reservation_id, give_back)


def forget_turn_give_backs(reservation_ids: Iterable[object]) -> None:
    socket_logging: Final = _socket_logging.get()
    if socket_logging is not None:
        _ = socket_logging.forget(reservation_ids)


def claim_turn_reservation(reservation_id: str) -> bool:
    socket_logging: Final = _socket_logging.get()
    return socket_logging is None or socket_logging.claim(reservation_id)


def keep_turn_reservations(reservation_ids: Iterable[object]) -> None:
    socket_logging: Final = _socket_logging.get()
    if socket_logging is not None:
        socket_logging.keep(reservation_ids)


async def give_back_turn_reservations(reservation_ids: Iterable[object]) -> None:
    socket_logging: Final = _socket_logging.get()
    if socket_logging is not None:
        await _given_back(socket_logging.forget(reservation_ids))
