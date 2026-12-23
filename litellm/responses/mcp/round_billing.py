from asyncio import CancelledError
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeVar

from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python

from litellm.cost.shared.response_usage import served_service_tier
from litellm.litellm_core_utils.agentic_followup_failure import (
    ServedRound,
    is_agentic_followup_failure,
    is_failed_response,
    later_round_failures_marked,
    mark_agentic_followup_failure,
    rounds_served_before,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params, served_from_cache, set_hidden_params
from litellm.litellm_core_utils.litellm_logging import BilledRoundsSpend
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.service_tier_utils import usage_with_service_tier
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import CostBreakdown, ModelResponse, Usage

_PER_REQUEST_KEYS: Final = frozenset({"discount_percent", "margin_percent", "margin_fixed_amount"})
_TOTALS_WITH_FIXED_MARGIN: Final = ("total_cost", "margin_total_amount")
_COST_BREAKDOWN: Final = TypeAdapter(CostBreakdown)
_STR_KEYED: Final = TypeAdapter(Mapping[str, object])
_JSONABLE_USAGE: Final = TypeAdapter(object)

_Round = TypeVar("_Round", ResponsesAPIResponse, ModelResponse)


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


def _summed_usage(first: BaseModel, final: BaseModel) -> object:
    return _JSONABLE_USAGE.validate_python(
        to_jsonable_python(_summed_mapping(first.model_dump(), final.model_dump()), fallback=dict)
    )


def merged_round_usage(first: ResponseAPIUsage | None, final: ResponseAPIUsage | None) -> ResponseAPIUsage | None:
    if first is None or final is None:
        return final if first is None else first
    return ResponseAPIUsage.model_validate(_summed_usage(first, final))


def merged_chat_usage(first: Usage, final: Usage) -> Usage:
    return Usage.model_validate(_summed_usage(first, final))


def _chat_usage(round_response: ResponsesAPIResponse | ModelResponse) -> Usage | None:
    if isinstance(round_response, ResponsesAPIResponse):
        return (
            None
            if round_response.usage is None
            else ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(round_response.usage)
        )
    usage: Final = getattr(round_response, "usage", None)
    return usage if isinstance(usage, Usage) else None


def _response_cost(round_response: ResponsesAPIResponse | ModelResponse) -> object:
    hidden_params: Final = get_hidden_params(round_response)
    return None if hidden_params is None else hidden_params.get("response_cost")


def has_billed_cost(round_response: ResponsesAPIResponse | ModelResponse) -> bool:
    return isinstance(_response_cost(round_response), (int, float))


def billed_nothing(round_response: _Round) -> _Round:
    billed: Final = round_response.model_copy()
    set_hidden_params(billed, {**(get_hidden_params(round_response) or {}), "response_cost": 0.0})
    return billed


def _usage_of_both_rounds(
    first: ResponsesAPIResponse | ModelResponse, final: ResponsesAPIResponse | ModelResponse
) -> ResponseAPIUsage | Usage | None:
    if isinstance(first, ResponsesAPIResponse) and isinstance(final, ResponsesAPIResponse):
        return merged_round_usage(first.usage, final.usage)
    first_usage: Final = _chat_usage(first)
    final_usage: Final = _chat_usage(final)
    if first_usage is None or final_usage is None:
        return final_usage if first_usage is None else first_usage
    return merged_chat_usage(first_usage, final_usage)


def _first_round_fixed_margin(
    first: ResponsesAPIResponse | ModelResponse,
    first_breakdown: CostBreakdown | None,
    final: ResponsesAPIResponse | ModelResponse,
    final_breakdown: CostBreakdown | None,
) -> float:
    if first_breakdown is None or final_breakdown is None or first_breakdown is final_breakdown:
        return 0.0
    if served_from_cache(first) or served_from_cache(final):
        return 0.0
    return first_breakdown.get("margin_fixed_amount", 0.0)


def _less_repeated_fixed_margin(summed: Mapping[str, object], repeated: float) -> Mapping[str, object]:
    charged_once: Final = MappingProxyType(
        {key: total - repeated for key in _TOTALS_WITH_FIXED_MARGIN if isinstance(total := summed.get(key), float)}
    )
    return MappingProxyType({**summed, **charged_once})


def _breakdowns_summed(
    first_breakdown: CostBreakdown, final_breakdown: CostBreakdown, repeated_fixed_margin: float
) -> CostBreakdown:
    return _COST_BREAKDOWN.validate_python(
        _less_repeated_fixed_margin(_summed_mapping(first_breakdown, final_breakdown), repeated_fixed_margin)
    )


def breakdown_less_repeated_fixed_margin(
    breakdown: CostBreakdown | None, repeated_fixed_margin: float
) -> CostBreakdown | None:
    if breakdown is None:
        return None
    return _COST_BREAKDOWN.validate_python(_less_repeated_fixed_margin(breakdown, repeated_fixed_margin))


def summed_cost_breakdown(
    first: ResponsesAPIResponse | ModelResponse,
    first_breakdown: CostBreakdown | None,
    final: ResponsesAPIResponse | ModelResponse,
    final_breakdown: CostBreakdown | None,
) -> CostBreakdown | None:
    """The breakdown of the charged rounds, or None when a charged round was priced without its own breakdown, since a
    partial one would disagree with the billed cost. The fixed margin is charged once per request, not once per round."""
    if served_from_cache(final):
        return None if served_from_cache(first) else first_breakdown
    if first_breakdown is final_breakdown:
        return None
    if served_from_cache(first):
        return final_breakdown
    if first_breakdown is None or final_breakdown is None:
        return None
    return _breakdowns_summed(
        first_breakdown, final_breakdown, _first_round_fixed_margin(first, first_breakdown, final, final_breakdown)
    )


def billed_for_every_round(
    first: _Round,
    first_breakdown: CostBreakdown | None,
    final: _Round,
    final_breakdown: CostBreakdown | None,
) -> _Round:
    """The final round's response carrying the usage and cost of both rounds, so the one logged row bills the request.

    Costs are summed per round rather than repriced from the summed usage, because a round's price can depend on its
    own size (tiered rates) or on charges the usage does not show (built-in tools, provider-reported costs). The fixed
    margin is charged once, at the final round's fee, since it is a per-request fee and the breakdown shows the final
    round's.
    """
    first_cost: Final = _response_cost(first)
    final_cost: Final = _response_cost(final)
    total_cost: Final = (
        first_cost + final_cost - _first_round_fixed_margin(first, first_breakdown, final, final_breakdown)
        if isinstance(first_cost, (int, float)) and isinstance(final_cost, (int, float))
        else None
    )
    billed: Final = final.model_copy(update=MappingProxyType({"usage": _usage_of_both_rounds(first, final)}))
    set_hidden_params(billed, {**(get_hidden_params(final) or {}), "response_cost": total_cost})
    return billed


@dataclass(frozen=True, slots=True)
class _FailureSpend:
    usage: Usage | None
    cost: float
    cost_breakdown: CostBreakdown | None


def _failure_spend(logging_obj: LiteLLMLoggingObj) -> _FailureSpend:
    usage: Final[object] = logging_obj.model_call_details.get("combined_usage_object")
    cost: Final[object] = logging_obj.model_call_details.get("response_cost")
    return _FailureSpend(
        usage if isinstance(usage, Usage) else None,
        float(cost) if isinstance(cost, (int, float)) else 0.0,
        logging_obj.cost_breakdown,
    )


def _spend_the_failed_round_recorded(recorded: _FailureSpend, before: _FailureSpend) -> BilledRoundsSpend | None:
    if recorded.usage is None or recorded.usage is before.usage:
        return None
    return BilledRoundsSpend(
        recorded.usage,
        recorded.cost,
        None if recorded.cost_breakdown is before.cost_breakdown else recorded.cost_breakdown,
    )


def spend_of_both_rounds(first: BilledRoundsSpend, failed: BilledRoundsSpend) -> BilledRoundsSpend:
    usage: Final = merged_chat_usage(first.usage, failed.usage)
    if first.cost_breakdown is None or failed.cost_breakdown is None:
        return BilledRoundsSpend(usage, first.cost + failed.cost, None)
    repeated_fixed_margin: Final = first.cost_breakdown.get("margin_fixed_amount", 0.0)
    return BilledRoundsSpend(
        usage,
        first.cost + failed.cost - repeated_fixed_margin,
        _breakdowns_summed(first.cost_breakdown, failed.cost_breakdown, repeated_fixed_margin),
    )


def _served_first_round(first: ResponsesAPIResponse | ModelResponse) -> ServedRound | None:
    first_usage: Final = _chat_usage(first)
    if first_usage is None or served_from_cache(first):
        return None
    first_cost: Final = _response_cost(first)
    return (
        usage_with_service_tier(first_usage, served_service_tier(first, None)),
        float(first_cost) if isinstance(first_cost, (int, float)) else 0.0,
    )


def _bill_every_round_on_failure(
    logging_obj: LiteLLMLoggingObj, first_round: ServedRound, before: _FailureSpend
) -> None:
    first_usage, first_cost = first_round
    failed: Final = _spend_the_failed_round_recorded(_failure_spend(logging_obj), before)
    if failed is None:
        logging_obj.record_served_rounds_for_failure((first_round,))
        return
    logging_obj.record_billed_rounds_for_failure(
        spend_of_both_rounds(BilledRoundsSpend(first_usage, first_cost, before.cost_breakdown), failed)
    )


@contextmanager
def every_round_billed_on_failure(logging_obj: object, first: ResponsesAPIResponse | ModelResponse) -> Generator[None]:
    before: Final = _failure_spend(logging_obj) if isinstance(logging_obj, LiteLLMLoggingObj) else None
    try:
        with later_round_failures_marked():
            yield
    except (Exception, CancelledError) as error:
        first_round: Final = _served_first_round(first)
        served_first: Final = () if first_round is None else (first_round,)
        if is_failed_response(error) or is_agentic_followup_failure(error):
            mark_agentic_followup_failure(error, (*served_first, *rounds_served_before(error)))
        if first_round is not None and isinstance(logging_obj, LiteLLMLoggingObj) and before is not None:
            _bill_every_round_on_failure(logging_obj, first_round, before)
        raise
