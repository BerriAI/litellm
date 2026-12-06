from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Final, Protocol

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import BilledRoundsSpend, UncachedPrice
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

PARKED_DISPATCH: Final = "_deferred_stream_complete_args"
DISPATCH_RELEASE: Final = "_on_deferred_stream_complete"
IN_FLIGHT_ROUND: Final = "_bill_in_flight_round_on_disconnect"
IN_FLIGHT_ROUNDS_FOR_FAILURE: Final = "_take_in_flight_rounds_for_failure"
HELD_ROUND_SPEND: Final = "_held_round_spend_for_failure"
SERVED_FROM_CACHE: Final = UncachedPrice(cost=0.0, cost_breakdown=None)


class DispatchesSuccessHandlers(Protocol):
    async def dispatch_success_handlers(
        self,
        result: object = None,
        start_time: object = None,
        end_time: object = None,
        cache_hit: object = None,
        prefer_async_handlers: bool = False,
    ) -> None: ...


class DeferredStreamRelease(Protocol):
    def __call__(self, *parked: object) -> Coroutine[object, object, None]: ...


class InFlightRoundBiller(Protocol):
    def __call__(self) -> Coroutine[object, object, None]: ...


class HeldRoundSpend(Protocol):
    def __call__(self) -> BilledRoundsSpend | None: ...


class InFlightRoundsForFailure(Protocol):
    def __call__(self) -> InFlightRoundBiller | None: ...


def success_dispatcher(logger: LiteLLMLoggingObj) -> DispatchesSuccessHandlers:
    return logger


@dataclass(frozen=True, slots=True)
class ParkedSuccess:
    assembled: object
    cache_hit: object
    logged_on: LiteLLMLoggingObj | None = None

    async def dispatch(self, request_logger: LiteLLMLoggingObj) -> None:
        logger: Final = request_logger if self.logged_on is None else self.logged_on
        await success_dispatcher(logger).dispatch_success_handlers(
            self.assembled, cache_hit=self.cache_hit, start_time=None, end_time=None, prefer_async_handlers=True
        )


def in_flight_round_biller(logging_obj: object) -> InFlightRoundBiller | None:
    biller: Final[InFlightRoundBiller | None] = getattr(logging_obj, IN_FLIGHT_ROUND, None)
    return biller if isinstance(logging_obj, LiteLLMLoggingObj) and callable(biller) else None


async def bill_in_flight_round(logging_obj: object) -> None:
    biller: Final = in_flight_round_biller(logging_obj)
    if biller is None:
        return
    try:
        await biller()
    except Exception as e:  # noqa: BLE001  # billing is best-effort, so the way the stream ended still stands
        verbose_logger.debug("Failed to bill the in-flight round of a stream that ended early: %s", e)


def take_in_flight_rounds_for_failure(logging_obj: object) -> InFlightRoundBiller | None:
    take: Final[InFlightRoundsForFailure | None] = getattr(logging_obj, IN_FLIGHT_ROUNDS_FOR_FAILURE, None)
    return take() if isinstance(logging_obj, LiteLLMLoggingObj) and callable(take) else None


def held_round_spend(logging_obj: object) -> BilledRoundsSpend | None:
    held: Final[HeldRoundSpend | None] = getattr(logging_obj, HELD_ROUND_SPEND, None)
    return held() if isinstance(logging_obj, LiteLLMLoggingObj) and callable(held) else None


def parked_success(parked: tuple[object, ...]) -> ParkedSuccess | None:
    match parked:
        case (assembled, cache_hit):
            return ParkedSuccess(assembled, cache_hit)
        case (assembled, cache_hit, LiteLLMLoggingObj() as logged_on):
            return ParkedSuccess(assembled, cache_hit, logged_on)
        case _:
            return None
