from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final

from litellm import verbose_logger
from litellm.cost.shared.receipt import Breakdown, BreakdownRecorder
from litellm.litellm_core_utils.llm_response_utils.response_metadata import response_ms_since_logging_start

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


@dataclass(frozen=True, slots=True)
class LoggedCall:
    """The fields of a logging object that pricing reads. It holds the object's own ``litellm_params`` and
    ``model_call_details`` dicts, not copies, and ``elapsed_ms`` asks the object for its response time."""

    model: str | None
    litellm_params: Mapping[str, object] | None
    model_info_api_key: object
    model_call_details: Mapping[str, object] | None
    breakdown_total: float | None
    prices_set_by_request: bool
    elapsed_ms: Callable[[], float]
    unreadable: Mapping[str, AttributeError]

    def _raise_if_unreadable(self, attribute: str) -> None:
        if (error := self.unreadable.get(attribute)) is not None:
            raise error

    def recorded_model(self) -> str | None:
        self._raise_if_unreadable("model")
        return self.model

    def recorded_litellm_params(self) -> Mapping[str, object] | None:
        self._raise_if_unreadable("litellm_params")
        return self.litellm_params

    def recorded_model_call_details(self) -> Mapping[str, object] | None:
        self._raise_if_unreadable("model_call_details")
        return self.model_call_details

    def required_model_call_details(self) -> Mapping[str, object]:
        details: Final = self.recorded_model_call_details()
        if details is None:
            raise AttributeError("'NoneType' object has no attribute 'get'")
        return details

    def recorded_breakdown_total(self) -> float | None:
        self._raise_if_unreadable("cost_breakdown")
        return self.breakdown_total


def _elapsed_ms(litellm_logging_obj: LitellmLoggingObject) -> float:
    reported_ms: Final = response_ms_since_logging_start(litellm_logging_obj)
    if reported_ms is not None and litellm_logging_obj.stream is not True:
        return reported_ms
    return litellm_logging_obj.get_response_ms()


def _breakdown_total(litellm_logging_obj: LitellmLoggingObject) -> float | None:
    breakdown: Final = litellm_logging_obj.cost_breakdown
    total: Final[object] = None if breakdown is None else breakdown.get("total_cost")
    return float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None


def _readable_breakdown_total(litellm_logging_obj: LitellmLoggingObject) -> float | None:
    try:
        return _breakdown_total(litellm_logging_obj)
    except AttributeError:
        return None


def _unreadable(litellm_logging_obj: LitellmLoggingObject) -> Mapping[str, AttributeError]:
    """The error each attribute pricing requires raises when read, kept so the read that needs it raises it."""
    errors: Final[dict[str, AttributeError]] = {}  # mutable-ok: filled once below and never changed after
    for attribute in ("model", "litellm_params", "model_call_details"):
        try:
            getattr(litellm_logging_obj, attribute)
        except AttributeError as error:
            errors[attribute] = error
    try:
        _breakdown_total(litellm_logging_obj)
    except AttributeError as error:
        errors["cost_breakdown"] = error
    return errors


def logged_call(litellm_logging_obj: LitellmLoggingObject | None) -> LoggedCall | None:
    if litellm_logging_obj is None:
        return None
    return LoggedCall(
        model=getattr(litellm_logging_obj, "model", None),
        litellm_params=getattr(litellm_logging_obj, "litellm_params", None),
        model_info_api_key=getattr(litellm_logging_obj, "model_info_api_key", None),
        model_call_details=getattr(litellm_logging_obj, "model_call_details", None),
        breakdown_total=_readable_breakdown_total(litellm_logging_obj),
        prices_set_by_request=getattr(litellm_logging_obj, "prices_set_by_request", False) is True,
        elapsed_ms=partial(_elapsed_ms, litellm_logging_obj),
        unreadable=_unreadable(litellm_logging_obj),
    )


def store_breakdown(litellm_logging_obj: LitellmLoggingObject | None, breakdown: Breakdown | None) -> None:
    if litellm_logging_obj is None or breakdown is None:
        return
    try:
        litellm_logging_obj.set_cost_breakdown(
            input_cost=breakdown.prompt_tokens_cost_usd_dollar,
            output_cost=breakdown.completion_tokens_cost_usd_dollar,
            total_cost=breakdown.total_cost_usd_dollar,
            cost_for_built_in_tools_cost_usd_dollar=breakdown.cost_for_built_in_tools_cost_usd_dollar,
            additional_costs=breakdown.additional_costs,
            original_cost=breakdown.original_cost,
            discount_percent=breakdown.discount_percent,
            discount_amount=breakdown.discount_amount,
            margin_percent=breakdown.margin_percent,
            margin_fixed_amount=breakdown.margin_fixed_amount,
            margin_total_amount=breakdown.margin_total_amount,
            cache_read_cost=breakdown.cache_read_cost,
            cache_creation_cost=breakdown.cache_creation_cost,
            reasoning_cost=breakdown.reasoning_cost,
            service_tier=breakdown.service_tier,
            data_residency=breakdown.data_residency,
            vertex_location=breakdown.vertex_location,
            billed_token_rates=breakdown.billed_token_rates,
        )
    except Exception as breakdown_error:  # noqa: BLE001  # a breakdown that fails to store never fails pricing
        verbose_logger.debug("Error storing cost breakdown: %s", breakdown_error)


@contextmanager
def storing_breakdown(litellm_logging_obj: LitellmLoggingObject | None) -> Generator[BreakdownRecorder | None]:
    """Yields the recorder pricing writes to and stores what it recorded on the logging object, also when pricing
    raises after recording. No logging object means no recorder, so pricing skips building a breakdown."""
    recorder: Final = None if litellm_logging_obj is None else BreakdownRecorder()
    try:
        yield recorder
    finally:
        store_breakdown(litellm_logging_obj, None if recorder is None else recorder.latest)
