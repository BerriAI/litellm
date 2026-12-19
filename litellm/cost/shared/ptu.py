from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.cost.shared.logged_call import LoggedCall
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.litellm_core_utils.ptu_pricing import azure_spillover, is_ptu_cost_attribution_enabled, ptu_terms

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def is_covered_by_ptu(
    model_info: Mapping[str, object],
    response_headers: Mapping[str, object] | None,
    additional_headers: Mapping[str, object] | None,
) -> bool:
    """Whether the reserved capacity's flat cost already pays for this request, so nothing is billed per token.

    Both conditions hold or the request is priced per token. Without the flag no flat cost accrues, so
    skipping the per-token cost would serve the deployment for free. A request Azure spilled onto
    pay-as-you-go capacity is not served by the reservation, so it keeps its per-token price.
    """
    if ptu_terms(model_info) is None:
        return False
    if not is_ptu_cost_attribution_enabled():
        return False
    return azure_spillover(response_headers, additional_headers) is None


def call_is_covered_by_ptu(litellm_logging_obj: LitellmLoggingObject | None, completion_response: object) -> bool:
    """``is_covered_by_ptu`` for the deployment and response headers the call's logging object recorded."""
    if litellm_logging_obj is None:
        return False
    model_info: Final = deployment_model_info(getattr(litellm_logging_obj, "litellm_params", None))
    if ptu_terms(model_info) is None:
        return False
    response_headers: Final[object] = litellm_logging_obj.model_call_details.get("response_headers")
    return is_covered_by_ptu(
        model_info=model_info,
        response_headers=response_headers if isinstance(response_headers, Mapping) else None,
        additional_headers=additional_headers_of(completion_response),
    )


def logged_call_is_covered_by_ptu(call: LoggedCall | None, completion_response: object) -> bool:
    """``call_is_covered_by_ptu`` for cost code, which reads the logging object through its ``LoggedCall``."""
    if call is None:
        return False
    model_info: Final = deployment_model_info(call.litellm_params)
    if ptu_terms(model_info) is None:
        return False
    response_headers: Final[object] = call.required_model_call_details().get("response_headers")
    return is_covered_by_ptu(
        model_info=model_info,
        response_headers=response_headers if isinstance(response_headers, Mapping) else None,
        additional_headers=additional_headers_of(completion_response),
    )


def additional_headers_of(result: object) -> Mapping[str, object] | None:
    hidden_params: Final[object] = getattr(result, HIDDEN_PARAMS_ATTR, None)
    headers: Final[object] = (
        hidden_params.get("additional_headers")
        if isinstance(hidden_params, dict)
        else getattr(hidden_params, "additional_headers", None)
    )
    return dict(headers) if isinstance(headers, Mapping) else None


def deployment_model_info(litellm_params: Mapping[str, object] | None) -> Mapping[str, object]:
    """The router-stamped deployment model_info from whichever metadata field carries it."""
    if litellm_params is None:
        return MappingProxyType({})
    for metadata_key in ("metadata", "litellm_metadata"):
        if not isinstance(metadata := litellm_params.get(metadata_key), Mapping):
            continue
        if model_info := metadata.get("model_info"):
            return model_info
    return MappingProxyType({})
