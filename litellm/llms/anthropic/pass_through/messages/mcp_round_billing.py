import asyncio
import contextvars
from asyncio import CancelledError
from collections.abc import Awaitable, Coroutine, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final, Protocol

from pydantic import ConfigDict, TypeAdapter, with_config
from pydantic_core import to_jsonable_python

from litellm._internal_context import internal_sub_call
from litellm.litellm_core_utils.hidden_params import served_from_cache
from litellm.litellm_core_utils.litellm_logging import EveryRoundSpend
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.pass_through.messages.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
from litellm.types.llms.anthropic import UsageIteration
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse, AnthropicUsage
from litellm.types.utils import CachingDetails, CostBreakdown, ModelResponse, Usage


@with_config(ConfigDict(extra="allow"))
class _ServedAnthropicUsage(AnthropicUsage):
    pass


@with_config(ConfigDict(extra="allow"))
class _ServedUsageIteration(UsageIteration):
    pass


_PER_REQUEST_KEYS: Final = frozenset({"discount_percent", "margin_percent", "margin_fixed_amount"})
_TOTALS_WITH_FIXED_MARGIN: Final = ("total_cost", "margin_total_amount")
_COST_BREAKDOWN: Final = TypeAdapter(CostBreakdown)
_STR_KEYED: Final = TypeAdapter(Mapping[str, object])
_JSONABLE_USAGE: Final = TypeAdapter(object)
_ANTHROPIC_USAGE: Final = TypeAdapter(_ServedAnthropicUsage)
_USAGE_ITERATION: Final = TypeAdapter(_ServedUsageIteration)
_DEFERRED_RELEASE: Final = "_on_deferred_stream_complete"
_DEFERRED_ARGS: Final = "_deferred_stream_complete_args"
_ITERATION_TOKEN_KEYS: Final = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _summed(first: object, final: object) -> object:
    if first is None:
        return final
    if final is None:
        return first
    if isinstance(first, bool) or isinstance(final, bool):
        return final
    if isinstance(first, (int, float)) and isinstance(final, (int, float)):
        return first + final
    if isinstance(first, Mapping) and isinstance(final, Mapping):
        return _summed_mapping(_STR_KEYED.validate_python(first), _STR_KEYED.validate_python(final))
    return final


def _summed_entry(key: str, first: Mapping[str, object], final: Mapping[str, object]) -> object:
    if key in _PER_REQUEST_KEYS:
        return final[key] if key in final else first[key]
    return _summed(first.get(key), final.get(key))


def _summed_mapping(first: Mapping[str, object], final: Mapping[str, object]) -> Mapping[str, object]:
    keys: Final = (*first, *(key for key in final if key not in first))
    return MappingProxyType({key: _summed_entry(key, first, final) for key in keys})


def _merged_chat_usage(first: Usage | None, final: Usage | None) -> Usage | None:
    if first is None or final is None:
        return final if first is None else first
    return Usage.model_validate(
        _JSONABLE_USAGE.validate_python(
            to_jsonable_python(_summed_mapping(first.model_dump(), final.model_dump()), fallback=dict)
        )
    )


def _usage_iterations(usage: AnthropicUsage) -> Sequence[UsageIteration]:
    if "iterations" in usage:
        return usage["iterations"]
    return (
        _USAGE_ITERATION.validate_python(
            {"type": "message", **{key: value for key, value in usage.items() if key in _ITERATION_TOKEN_KEYS}}
        ),
    )


def _merged_anthropic_usage(first: AnthropicUsage | None, final: AnthropicUsage | None) -> AnthropicUsage | None:
    if first is None or final is None:
        return final if first is None else first
    summed: Final = _summed_mapping(first, final)
    served: Final = _ANTHROPIC_USAGE.validate_python(
        to_jsonable_python(
            {key: value for key, value in summed.items() if key != "iterations" and value is not None}, fallback=dict
        )
    )
    if "iterations" not in first and "iterations" not in final:
        return served
    return {**served, "iterations": (*_usage_iterations(first), *_usage_iterations(final))}


def _repeated_fixed_margin(first_breakdown: CostBreakdown | None, final_breakdown: CostBreakdown | None) -> float:
    if first_breakdown is None or final_breakdown is None or first_breakdown is final_breakdown:
        return 0.0
    return first_breakdown.get("margin_fixed_amount", 0.0)


def _less_repeated_fixed_margin(summed: Mapping[str, object], repeated: float) -> Mapping[str, object]:
    charged_once: Final = MappingProxyType(
        {key: total - repeated for key in _TOTALS_WITH_FIXED_MARGIN if isinstance(total := summed.get(key), float)}
    )
    return MappingProxyType({**summed, **charged_once})


def _breakdown_of_rounds(
    first_breakdown: CostBreakdown | None,
    first_cached: bool,
    final_breakdown: CostBreakdown | None,
    final_cached: bool,
) -> CostBreakdown | None:
    if final_cached:
        return None if first_cached else first_breakdown
    if first_cached:
        return final_breakdown
    if first_breakdown is None or final_breakdown is None or first_breakdown is final_breakdown:
        return None
    return _COST_BREAKDOWN.validate_python(
        _less_repeated_fixed_margin(
            _summed_mapping(first_breakdown, final_breakdown),
            _repeated_fixed_margin(first_breakdown, final_breakdown),
        )
    )


@dataclass(frozen=True, slots=True)
class RoundCharge:
    cost: float | None
    cost_breakdown: CostBreakdown | None
    served_from_cache: bool

    def then(self, later: "RoundCharge") -> "RoundCharge":
        repeated: Final = _repeated_fixed_margin(self.cost_breakdown, later.cost_breakdown)
        return RoundCharge(
            None if self.cost is None or later.cost is None else self.cost + later.cost - repeated,
            _breakdown_of_rounds(
                self.cost_breakdown, self.served_from_cache, later.cost_breakdown, later.served_from_cache
            ),
            self.served_from_cache and later.served_from_cache,
        )


class _AnthropicUsageTranslation(Protocol):
    def calculate_usage(self, usage_object: Mapping[str, object], reasoning_content: str | None) -> Usage: ...


def _anthropic_usage_translation() -> _AnthropicUsageTranslation:
    return AnthropicConfig()


_USAGE_TRANSLATION: Final = _anthropic_usage_translation()


def _chat_usage_of(usage: AnthropicUsage | None) -> Usage | None:
    if usage is None:
        return None
    return _USAGE_TRANSLATION.calculate_usage(usage_object=usage, reasoning_content=None)


@dataclass(frozen=True, slots=True)
class BilledRounds:
    response: AnthropicMessagesResponse
    usage: AnthropicUsage | None
    charge: RoundCharge
    chat_usage: Usage | None
    replaced_reply_id: str | None = None
    rounds: int = 1

    def then(self, later: "BilledRounds") -> "BilledRounds":
        return BilledRounds(
            later.response,
            _merged_anthropic_usage(self.usage, later.usage),
            self.charge.then(later.charge),
            _merged_chat_usage(self.chat_usage, later.chat_usage),
            later.replaced_reply_id,
            self.rounds + 1,
        )

    @property
    def spend(self) -> EveryRoundSpend:
        return EveryRoundSpend(
            self.chat_usage, self.charge.cost, self.charge.cost_breakdown, self.charge.served_from_cache
        )

    def served(self, client_response: AnthropicMessagesResponse) -> AnthropicMessagesResponse:
        if self.rounds == 1 or self.usage is None:
            return client_response
        return {**client_response, "usage": self.usage}


@dataclass(frozen=True, slots=True)
class _RoundStart:
    bridged: ModelResponse | None
    breakdown: CostBreakdown | None
    caching: CachingDetails | None
    replaced_answer: object


def _served_from_the_response_cache(
    logging_obj: LiteLLMLoggingObj, response: AnthropicMessagesResponse, before: _RoundStart
) -> bool:
    caching: Final = logging_obj.caching_details
    return served_from_cache(response) or (
        caching is not before.caching and caching is not None and caching.get("cache_hit") is True
    )


@dataclass(frozen=True, slots=True)
class RoundBilling:
    logging_obj: LiteLLMLoggingObj | None

    @classmethod
    def of(cls, logging_obj: object) -> "RoundBilling":
        return cls(logging_obj if isinstance(logging_obj, LiteLLMLoggingObj) else None)

    def start(self) -> None:
        if self.logging_obj is not None:
            self.logging_obj.forget_an_earlier_attempts_bridged_response()

    async def round(self, call: Awaitable[AnthropicMessagesResponse]) -> BilledRounds:
        logging_obj: Final = self.logging_obj
        if logging_obj is None:
            unlogged: Final = await call
            usage: Final = unlogged.get("usage")
            return BilledRounds(unlogged, usage, RoundCharge(None, None, False), _chat_usage_of(usage))
        before: Final = _RoundStart(
            logging_obj.bridged_model_response,
            logging_obj.cost_breakdown,
            logging_obj.caching_details,
            logging_obj.answer_an_agentic_loop_replaced,
        )
        with internal_sub_call(logging_obj.litellm_call_id):
            response: Final = await call
        return self._billed(logging_obj, response, before)

    @staticmethod
    def _billed(
        logging_obj: LiteLLMLoggingObj, response: AnthropicMessagesResponse, before: _RoundStart
    ) -> BilledRounds:
        own_answer: Final = _own_answer(logging_obj, response, before)
        if isinstance(own_answer, ModelResponse):
            logging_obj.record_bridged_model_response(own_answer)
        cached: Final = _served_from_the_response_cache(logging_obj, response, before)
        charge: Final = RoundCharge(0.0, None, True) if cached else _uncached_charge(logging_obj, own_answer, before)
        return BilledRounds(
            response,
            response.get("usage"),
            charge,
            _own_chat_usage(logging_obj, own_answer, before),
            None if own_answer is response else _reply_id(own_answer),
        )

    @contextmanager
    def billed_on_failure(self, billed: BilledRounds) -> Generator[None]:
        try:
            yield
        except (Exception, CancelledError):
            if self.logging_obj is not None and not billed.charge.served_from_cache:
                self.logging_obj.record_every_round_spend_for_failure(billed.spend)
            raise

    def finish(
        self, billed: BilledRounds, client_response: AnthropicMessagesResponse, stream: bool
    ) -> AnthropicMessagesResponse | FakeAnthropicMessagesStreamIterator:
        served: Final = billed.served(client_response)
        logging_obj: Final = self.logging_obj
        if logging_obj is not None:
            _record_rounds(logging_obj, billed)
        if not stream:
            return served
        if logging_obj is None:
            return FakeAnthropicMessagesStreamIterator(served)
        return BilledRoundsStream(served, _RoundsLog(logging_obj, served))


def _record_rounds(logging_obj: LiteLLMLoggingObj, billed: BilledRounds) -> None:
    if billed.replaced_reply_id is not None:
        logging_obj.record_replaced_last_round_reply_id(billed.replaced_reply_id)
    if billed.rounds > 1:
        logging_obj.record_every_round_spend(billed.spend)
        return
    if billed.charge.served_from_cache:
        logging_obj.record_every_round_spend(EveryRoundSpend(None, None, None, True))
        return
    if billed.charge.cost_breakdown is not None:
        logging_obj.record_every_round_breakdown(billed.charge.cost_breakdown)


def _reply_id(answer: object) -> str | None:
    if isinstance(answer, ModelResponse):
        return answer.id
    reply_id: Final = _STR_KEYED.validate_python(answer).get("id") if isinstance(answer, Mapping) else None
    return reply_id if isinstance(reply_id, str) else None


def _own_answer(logging_obj: LiteLLMLoggingObj, response: AnthropicMessagesResponse, before: _RoundStart) -> object:
    replaced: Final = logging_obj.answer_an_agentic_loop_replaced
    return response if replaced is before.replaced_answer or replaced is None else replaced


def _own_chat_usage(logging_obj: LiteLLMLoggingObj, own_answer: object, before: _RoundStart) -> Usage | None:
    bridged: Final = logging_obj.bridged_model_response
    bridged_usage: Final[object] = None if bridged is before.bridged else getattr(bridged, "usage", None)
    if isinstance(bridged_usage, Usage):
        return bridged_usage
    usage: Final = _STR_KEYED.validate_python(own_answer).get("usage") if isinstance(own_answer, Mapping) else None
    return None if usage is None else _chat_usage_of(_ANTHROPIC_USAGE.validate_python(usage))


def _uncached_charge(logging_obj: LiteLLMLoggingObj, response: object, before: _RoundStart) -> RoundCharge:
    with logging_obj.pricing_left_unrecorded():
        cost: Final = logging_obj.response_cost_calculator(result=response, cache_hit=False)
        breakdown: Final = logging_obj.cost_breakdown
    return RoundCharge(cost, None if breakdown is before.breakdown else breakdown, False)


class _DispatchesSuccessHandlers(Protocol):
    async def dispatch_success_handlers(
        self,
        result: object = None,
        start_time: object = None,
        end_time: object = None,
        cache_hit: object = None,
        prefer_async_handlers: bool = False,
    ) -> None: ...


def _success_dispatcher(logging_obj: LiteLLMLoggingObj) -> _DispatchesSuccessHandlers:
    return logging_obj


def _log_off_the_request(logging: Coroutine[object, None, None]) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        from litellm.litellm_core_utils.thread_pool_executor import executor

        executor.submit(contextvars.copy_context().run, asyncio.run, logging)
        return
    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=logging)


class _RoundsLog:
    def __init__(self, logging_obj: LiteLLMLoggingObj, served: AnthropicMessagesResponse) -> None:
        self._logging_obj: Final = logging_obj
        self._served: Final = served
        self._dispatched = False

    def _success_log(self) -> Coroutine[object, None, None]:
        return self._success_log_unless_refused(
            datetime.now()  # noqa: DTZ005  # naive to match the logging pipeline start_time
        )

    async def _success_log_unless_refused(self, end_time: datetime) -> None:
        if not self._logging_obj.claim_stream_success():
            return
        await _success_dispatcher(self._logging_obj).dispatch_success_handlers(
            self._served,
            start_time=self._logging_obj.start_time,
            end_time=end_time,
            cache_hit=None,
            prefer_async_handlers=True,
        )

    def finish(self, *, teardown: bool) -> None:
        if self._dispatched:
            return
        self._dispatched = True
        if getattr(self._logging_obj, _DEFERRED_RELEASE, None) is not None and not teardown:
            setattr(self._logging_obj, _DEFERRED_ARGS, (self._success_log(),))
            return
        _log_off_the_request(self._success_log())


class BilledRoundsStream(FakeAnthropicMessagesStreamIterator):
    def __init__(self, response: AnthropicMessagesResponse, rounds_log: _RoundsLog) -> None:
        super().__init__(response)
        self._rounds_log: Final = rounds_log

    async def __anext__(self) -> bytes:
        try:
            return await super().__anext__()
        except StopAsyncIteration:
            self._rounds_log.finish(teardown=False)
            raise

    def __next__(self) -> bytes:
        try:
            return super().__next__()
        except StopIteration:
            self._rounds_log.finish(teardown=False)
            raise

    async def aclose(self) -> None:
        self._rounds_log.finish(teardown=True)

    def __del__(self) -> None:
        self._rounds_log.finish(teardown=True)
