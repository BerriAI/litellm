from __future__ import annotations

from collections.abc import Callable
from typing import Final

from litellm import verbose_logger
from litellm.cost.shared.constants import ATTRIBUTE_VALUE, NO_HIDDEN_VALUE, SupportsGetWithDefault
from litellm.cost.shared.cost_request import Candidate, CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import ai21_catalog_candidates, azure_openai_catalog_candidates
from litellm.cost.shared.response_costs import model_is_none_error
from litellm.cost.shared.response_usage import ResponseTokenCounts, response_token_counts
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.utils import token_counter

_PROVIDERS_WITH_CATALOG_FALLBACKS: Final = frozenset({"ai21_chat", "azure"})


def cost_candidates(
    potential_model_names: tuple[tuple[str | None, str | None], ...],
    request_pricing_provider: str | None,
    completion_response: object | None,
) -> tuple[Candidate, ...]:
    catalog_fallbacks: Final = (
        *ai21_catalog_candidates(potential_model_names, request_pricing_provider, completion_response),
        *azure_openai_catalog_candidates(potential_model_names, request_pricing_provider, completion_response),
    )
    total: Final = len(potential_model_names) + len(catalog_fallbacks)
    return (
        *(
            Candidate(
                model=model,
                pricing_provider=pricing_provider,
                request_provider=request_pricing_provider,
                is_catalog_fallback=False,
                is_last_primary=index == len(potential_model_names) - 1,
                is_last=index == total - 1,
            )
            for index, (model, pricing_provider) in enumerate(potential_model_names)
        ),
        *(
            Candidate(
                model=model,
                pricing_provider=pricing_provider,
                request_provider=None,
                is_catalog_fallback=True,
                is_last_primary=False,
                is_last=len(potential_model_names) + index == total - 1,
            )
            for index, (model, pricing_provider) in enumerate(catalog_fallbacks)
        ),
    )


def _token_counts(request: CostRequest, model: str | None, *, completion_as_given: bool) -> ResponseTokenCounts:
    if request.response_carries_usage:
        return response_token_counts(request.completion_response)
    if model is None:
        raise model_is_none_error(request.completion_response, request.litellm_logging_obj)
    return ResponseTokenCounts(
        prompt_tokens=(
            token_counter(model=model, messages=request.messages)  # pyright: ignore[reportArgumentType]  # messages are caller supplied chat messages
            if len(request.messages) > 0
            else token_counter(model=model, text=request.prompt)
            if len(request.prompt) > 0
            else 0
        ),
        completion_tokens=token_counter(
            model=model,
            text=request.completion  # pyright: ignore[reportArgumentType]  # the flat fee routes count the caller's value as given
            if completion_as_given or request.completion is None or isinstance(request.completion, str)
            else list(request.completion),
        ),
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
    )


def raise_unless_a_candidate_counts_tokens(request: CostRequest, *, requires_model: bool) -> None:
    """A2A and MCP calls bill a flat fee, and still raise what token counting raises when no candidate gets through it."""
    for candidate in request.candidates:
        try:
            _ = _token_counts(request, candidate.model, completion_as_given=True)
            if requires_model and candidate.model is None:
                raise model_is_none_error(request.completion_response, request.litellm_logging_obj)
        except Exception:  # noqa: BLE001  # a failing candidate gives way to the next one, whatever it raised
            if candidate.is_last or (candidate.is_last_primary and request.custom_llm_provider != "ai21_chat"):
                raise
        else:
            return
    raise _no_candidate_priced_error(request)


def _no_candidate_priced_error(request: CostRequest) -> Exception:
    return Exception(
        f"Unable to calculate cost for received potential model names - {tuple((c.model, c.pricing_provider) for c in request.candidates if not c.is_catalog_fallback)}"
    )


def _response_stated_provider(
    request: CostRequest, hidden_params: object, custom_llm_provider: str | None
) -> str | None:
    return request.pricing_provider or require_attributes(hidden_params, SupportsGetWithDefault, "get").get(  # pyright: ignore[reportReturnType]  # hidden params carry the provider as a string
        "custom_llm_provider", custom_llm_provider or None
    )


def _response_stated_region(hidden_params: object, region_name: str | None) -> str | None:
    hidden_region_name: Final = require_attributes(
        ATTRIBUTE_VALUE.validate_python(hidden_params), SupportsGetWithDefault, "get"
    ).get("region_name", NO_HIDDEN_VALUE)
    return hidden_region_name if hidden_region_name is None or isinstance(hidden_region_name, str) else region_name


def _inferred_model_and_provider(model: str) -> tuple[str, str | None]:
    try:
        stripped_model, provider = resolve_model_and_provider_for_metadata(model=model)
    except Exception as e:  # noqa: BLE001  # a model name with no known provider is still priced by its name
        verbose_logger.debug("completion_cost() - Error inferring custom_llm_provider - %s", e)
        return model, None
    return stripped_model, provider


def first_priced_candidate_cost(
    request: CostRequest, price: Callable[[CostRequest, ResolvedCandidate], float]
) -> float:
    """Price the request under each candidate model name in order and return the first cost that resolves.

    The provider and region a candidate settles on carry over to the next candidate, as they always have.
    """
    custom_llm_provider = request.custom_llm_provider  # rebind-ok: carries over to the next candidate
    region_name = request.region_name  # rebind-ok: carries over to the next candidate
    for candidate in request.candidates:
        try:
            verbose_logger.debug("selected model name for cost calculation: %s", candidate.model)
            token_counts = _token_counts(request, candidate.model, completion_as_given=False)
            hidden_params = (
                getattr(request.completion_response, "_hidden_params", None) if request.response_carries_usage else None
            )
            if hidden_params is not None:
                custom_llm_provider = _response_stated_provider(request, hidden_params, custom_llm_provider)
                region_name = _response_stated_region(hidden_params, region_name)
            if candidate.model is None:
                raise model_is_none_error(request.completion_response, request.litellm_logging_obj)
            model, custom_llm_provider = (
                _inferred_model_and_provider(candidate.model)
                if custom_llm_provider is None
                else (candidate.model, custom_llm_provider)
            )
            return price(
                request,
                ResolvedCandidate(
                    candidate=candidate,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    region_name=region_name,
                    token_counts=token_counts,
                ),
            )
        except Exception as e:  # noqa: BLE001  # any pricing failure moves on to the next candidate
            verbose_logger.debug("completion_cost() - Error calculating cost for model=%s - %s", candidate.model, e)
            if candidate.is_last or (
                candidate.is_last_primary and custom_llm_provider not in _PROVIDERS_WITH_CATALOG_FALLBACKS
            ):
                raise
    raise _no_candidate_priced_error(request)
