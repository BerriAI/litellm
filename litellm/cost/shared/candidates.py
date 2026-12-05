from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from itertools import accumulate, islice
from typing import TYPE_CHECKING, Final, Generic, TypeVar

from pydantic import BaseModel

import litellm
from litellm import verbose_logger
from litellm.cost.shared.constants import ATTRIBUTE_VALUE, NO_HIDDEN_VALUE, SupportsGetWithDefault
from litellm.cost.shared.model_resolution import (
    LOGGED_LITELLM_PARAMS,
    ai21_catalog_candidates,
    base_model_for_pricing,
    base_model_pricing_provider,
    get_provider_for_cost_calc,
    invoked_model_id_for_cost,
    priced_candidates_before_unpriced_rules,
    routed_model_pricing_provider,
    select_model_name_for_cost_calc,
    subscription_api_rate_model,
)
from litellm.cost.shared.response_costs import model_is_none_error
from litellm.cost.shared.response_usage import get_response_model
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.types.llms.openai import HttpxBinaryResponseContent

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


@dataclass(frozen=True, slots=True)
class ModelNameCandidates:
    priced_base_model: str | None
    pricing_provider_override: str | None
    invoked_model_id: str | None
    selected_model: str | None
    request_pricing_provider: str | None
    names: tuple[tuple[str | None, str | None], ...]


def model_name_candidates(
    *,
    model: str | None,
    completion_response: object,
    custom_llm_provider: str | None,
    custom_pricing: bool | None,
    base_model: str | None,
    router_model_id: str | None,
    region_name: str | None,
    optional_params: Mapping[str, object] | None,
    litellm_logging_obj: LitellmLoggingObject | None,
) -> ModelNameCandidates:
    """The model names `completion_cost` tries in order, with the pricing provider each one is looked up under"""
    priced_base_model: Final = base_model_for_pricing(base_model) or (
        subscription_api_rate_model(model, custom_llm_provider) if custom_pricing is not True else None
    )
    base_model_provider: Final = (
        base_model_pricing_provider(
            priced_base_model,
            get_provider_for_cost_calc(
                model=model,
                custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
            ),
        )
        if priced_base_model is not None and custom_pricing is not True
        else None
    )
    pricing_provider_override: Final = base_model_provider or (
        routed_model_pricing_provider(model, get_response_model(completion_response), custom_llm_provider)
        if base_model is None and custom_pricing is not True
        else None
    )
    invoked_model_id: Final = invoked_model_id_for_cost(
        LOGGED_LITELLM_PARAMS.validate_python(optional_params) if optional_params is not None else None,
        litellm_logging_obj,
    )
    selected_model: Final = select_model_name_for_cost_calc(
        model=model,
        completion_response=completion_response,
        custom_llm_provider=pricing_provider_override or custom_llm_provider,
        custom_pricing=custom_pricing,
        base_model=priced_base_model,
        router_model_id=router_model_id,
        region_name=region_name,
        invoked_model_id=invoked_model_id,
    )
    request_pricing_provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else None
    raw_candidates: Final = (
        (selected_model, pricing_provider_override or request_pricing_provider),
        (get_response_model(completion_response), request_pricing_provider),
        *(((model, request_pricing_provider),) if model is not None else ()),
    )
    return ModelNameCandidates(
        priced_base_model=priced_base_model,
        pricing_provider_override=pricing_provider_override,
        invoked_model_id=invoked_model_id,
        selected_model=selected_model,
        request_pricing_provider=request_pricing_provider,
        names=raw_candidates if custom_pricing is True else priced_candidates_before_unpriced_rules(raw_candidates),
    )


_Counted = TypeVar("_Counted")


@dataclass(frozen=True, slots=True)
class Candidate:
    model: str
    custom_llm_provider: str | None
    region_name: str | None
    name: str
    listed_pricing_provider: str | None = None
    from_ai21_catalog: bool = False


def response_carries_usage(completion_response: object) -> bool:
    return completion_response is not None and (
        isinstance(completion_response, (BaseModel, dict))
        or (isinstance(completion_response, HttpxBinaryResponseContent) and completion_response.usage is not None)
    )


def resolved_candidate(model: str, custom_llm_provider: str | None, region_name: str | None) -> Candidate:
    if custom_llm_provider is not None:
        return Candidate(model, custom_llm_provider, region_name, model)
    try:
        stripped_model, inferred_provider, _, _ = litellm.get_llm_provider(model=model)
    except Exception as e:
        verbose_logger.debug("completion_cost() - Error inferring custom_llm_provider - %s", e)
        return Candidate(model, None, region_name, model)
    return Candidate(stripped_model, inferred_provider, region_name, model)


@dataclass(frozen=True, slots=True)
class _Attempt(Generic[_Counted]):
    name: str | None
    provider: str | None
    counted_candidate: tuple[Candidate, _Counted] | None


def _price_from(
    names: tuple[tuple[str | None, str | None], ...],
    tried_before_ai21: int,
    carried_provider: str | None,
    region_name: str | None,
    provider_for: Callable[[str | None], str | None],
    completion_response: object,
    litellm_logging_obj: LitellmLoggingObject | None,
    count: Callable[[str], _Counted],
    price: Callable[[Candidate, _Counted], float],
) -> float:
    def is_last_attempt(index: int, provider: str | None) -> bool:
        return index == len(names) - 1 or (index == tried_before_ai21 - 1 and provider != "ai21_chat")

    def next_attempt(
        previous: _Attempt[_Counted], listed: tuple[int, tuple[str | None, str | None]]
    ) -> _Attempt[_Counted]:
        index, (name, listed_pricing_provider) = listed
        custom_llm_provider: Final = provider_for(previous.provider)
        if name is None:
            return _Attempt(name, custom_llm_provider, None)
        try:
            counted: Final = count(name)
        except Exception as e:
            verbose_logger.debug("completion_cost() - Error calculating cost for model=%s - %s", name, e)
            if is_last_attempt(index, custom_llm_provider):
                raise
            return _Attempt(name, custom_llm_provider, None)
        candidate: Final = replace(
            resolved_candidate(name, custom_llm_provider, region_name),
            listed_pricing_provider=listed_pricing_provider,
            from_ai21_catalog=index >= tried_before_ai21,
        )
        return _Attempt(name, candidate.custom_llm_provider, (candidate, counted))

    attempts: Final = islice(
        accumulate(enumerate(names), next_attempt, initial=_Attempt[_Counted](None, carried_provider, None)),
        1,
        None,
    )
    for index, attempt in enumerate(attempts):
        try:
            if attempt.name is None:
                raise model_is_none_error(f"{completion_response}", litellm_logging_obj)
            if attempt.counted_candidate is not None:
                return price(*attempt.counted_candidate)
        except Exception as e:
            verbose_logger.debug("completion_cost() - Error calculating cost for model=%s - %s", attempt.name, e)
            if is_last_attempt(index, attempt.provider):
                raise
    raise model_is_none_error(f"{completion_response}", litellm_logging_obj)


def price_first_candidate(
    candidates: ModelNameCandidates,
    *,
    completion_response: object,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    price: Callable[[Candidate], float],
) -> float:
    return price_first_counted_candidate(
        candidates,
        completion_response=completion_response,
        custom_llm_provider=custom_llm_provider,
        pricing_provider=pricing_provider,
        region_name=region_name,
        litellm_logging_obj=litellm_logging_obj,
        count=lambda _name: None,
        price=lambda candidate, _counted: price(candidate),
    )


def price_first_counted_candidate(
    candidates: ModelNameCandidates,
    *,
    completion_response: object,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    count: Callable[[str], _Counted],
    price: Callable[[Candidate, _Counted], float],
) -> float:
    """Price the first candidate model name that neither `count` nor `price` raises for.

    `count` reads a candidate's raw name before its provider is inferred, so a name it raises for leaves the
    carried provider as it was.

    The provider and region the response carries in its hidden params win over the caller's. A provider inferred
    from one candidate's name is kept for the candidates after it unless the hidden params name one.
    """
    hidden_params: Final[object] = (
        getattr(completion_response, "_hidden_params", None) if response_carries_usage(completion_response) else None
    )
    hidden: Final = (
        None
        if hidden_params is None
        else require_attributes(ATTRIBUTE_VALUE.validate_python(hidden_params), SupportsGetWithDefault, "get")
    )
    hidden_region_name: Final[object] = (
        NO_HIDDEN_VALUE if hidden is None else hidden.get("region_name", NO_HIDDEN_VALUE)
    )

    def provider_for(carried: str | None) -> str | None:
        if hidden is None:
            return carried
        hidden_provider: Final = pricing_provider or hidden.get("custom_llm_provider", carried or None)
        return hidden_provider if hidden_provider is None or isinstance(hidden_provider, str) else carried

    names: Final = (
        *candidates.names,
        *ai21_catalog_candidates(candidates.names, candidates.request_pricing_provider, completion_response),
    )
    return _price_from(
        names,
        len(candidates.names),
        custom_llm_provider,
        hidden_region_name if hidden_region_name is None or isinstance(hidden_region_name, str) else region_name,
        provider_for,
        completion_response,
        litellm_logging_obj,
        count,
        price,
    )
