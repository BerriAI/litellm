from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias, cast

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm import verbose_logger
from litellm.constants import PROVIDERS_WHOSE_ROW_DESCRIBES_AN_UNPREFIXED_BASE_MODEL, SUBSCRIPTION_BACKED_PROVIDERS
from litellm.cost.shared.model_info import base_model_info_for_cost
from litellm.cost.shared.model_info import model_info_for_cost as cost_map_model_info
from litellm.cost.shared.response_usage import get_response_model as _get_response_model
from litellm.litellm_core_utils.aws_partition import contains_bedrock_arn
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.get_llm_provider_logic import (
    declared_provider,
    resolve_model_and_provider_for_metadata,
)
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
from litellm.llms.fireworks_ai.common_utils import resolve_fireworks_resource_name
from litellm.types.utils import LlmProvidersSet, ModelInfo, ModelInfoBase, is_server_derived_pricing_key
from litellm.utils import (
    ModelInfoLookupMiss,
    cached_cost_map_key,
    cost_map_entry_foreign_provider,
    mapped_model_fill_missing,
    pricing_with_overrides,
    registered_row_model_info,
    runtime_model_cost_registrations,
    unmapped_model_generalization,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def is_azure_model_router(model: str) -> bool:
    """
    Check if the model is Azure AI Foundry Model Router.

    Detects patterns like:
    - "azure-model-router"
    - "model-router"
    - "model_router/<actual-model>"
    - "model-router/<actual-model>"

    Args:
        model: The model name

    Returns:
        bool: True if this is a model router model
    """
    model_lower: Final = model.lower()
    return "model-router" in model_lower or "model_router" in model_lower or model_lower == "azure-model-router"


def has_hidden_params(obj: object) -> bool:
    return hasattr(obj, "_hidden_params")


def get_provider_for_cost_calc(
    model: str | None,
    custom_llm_provider: str | None = None,
) -> str | None:
    if custom_llm_provider is not None:
        return custom_llm_provider
    if model is None:
        return None
    try:
        _, custom_llm_provider = resolve_model_and_provider_for_metadata(model=model)
    except Exception as e:
        verbose_logger.debug(
            "litellm.cost.dispatch.py::_get_provider_for_cost_calc() - Error inferring custom_llm_provider - %s", e
        )
        return None

    return custom_llm_provider


def get_hidden_str_for_cost_calc(hidden_params: object, key: str) -> str | None:
    if not isinstance(hidden_params, Mapping):
        return None
    value: Final[object] = hidden_params.get(key)
    return value if isinstance(value, str) and value else None


_NON_TOKEN_RATE_FIELDS: Final = frozenset(
    {
        "cost_per_second",
        "input_cost_per_second",
        "output_cost_per_second",
        "input_cost_per_query",
        "input_cost_per_text_message",
        "input_cost_per_character",
        "output_cost_per_character",
        "tiered_pricing",
    }
)


def _is_rate_field(field: str) -> bool:
    return field in _NON_TOKEN_RATE_FIELDS or ("cost_per" in field and "token" in field)


def cost_map_entry_prices_anything(entry: Mapping[str, object]) -> bool:
    return any(value is not None and _is_rate_field(field) for field, value in entry.items())


def _bedrock_registration_has_prices(entry: Mapping[str, object]) -> bool:
    return cost_map_entry_prices_anything(entry) or any(
        value is not None and field.startswith("cache_") and is_server_derived_pricing_key(field)
        for field, value in entry.items()
    )


def _bedrock_cost_registration(model: str | None) -> tuple[str, Mapping[str, object]] | None:
    if model is None:
        return None
    return next(
        (
            (key, entry)
            for key, entry in runtime_model_cost_registrations(model, "bedrock")
            if _bedrock_registration_has_prices(entry)
        ),
        None,
    )


def bedrock_pricing_info(
    model: str | None,
    invoked_model_id: str | None,
    custom_llm_provider: str | None,
    explicit_pricing: bool,
) -> ModelInfo | None:
    if explicit_pricing or custom_llm_provider != "bedrock" or not model:
        return None
    registration: Final = _bedrock_cost_registration(model)
    profile: Final = cost_map_model_info(invoked_model_id, "bedrock") if invoked_model_id else None
    profile_prices: Final = cost_map_key_declared_prices(profile["key"]) if profile is not None else None
    if profile is None or not profile_prices:
        return cost_map_model_info(registration[0], None) if registration is not None else None
    overrides: Final = registration[1] if registration is not None and registration[0] != profile["key"] else {}
    served_rates: Final = _served_model_rates(model, profile["key"])
    if not overrides and not served_rates:
        return profile
    return cast(
        ModelInfo,
        {
            **{field: value for field, value in profile.items() if not is_server_derived_pricing_key(field)},
            **pricing_with_overrides(pricing_with_overrides(served_rates, profile_prices), overrides),
        },
    )


def _served_model_rates(model: str, profile_key: str) -> Mapping[str, object]:
    served: Final = cost_map_model_info(model, "bedrock")
    if served is None or served["key"] == profile_key:
        return {}
    return _declared_pricing_fields(declared_cost_map_pricing(served["key"], model, "bedrock"))


def cost_map_key_prices_anything(key: str) -> bool:
    entry: Final = raw_cost_map_entry(key)
    return entry is not None and cost_map_entry_prices_anything(entry)


def _declared_pricing_fields(entry: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {field: value for field, value in entry.items() if value is not None and is_server_derived_pricing_key(field)}
    )


def cost_map_key_declared_prices(key: str) -> Mapping[str, object]:
    return _declared_pricing_fields(raw_cost_map_entry(key) or {})


def _declares_rates(model_info: ModelInfo | None) -> bool:
    return model_info is not None and cost_map_key_prices_anything(model_info["key"])


def bedrock_profile_pricing(profile_key: str, overrides: Mapping[str, object]) -> Mapping[str, object]:
    return pricing_with_overrides(cost_map_key_declared_prices(profile_key), overrides)


def unpriced_bedrock_arn(model: str) -> bool:
    if not contains_bedrock_arn(model):
        return False
    key: Final = cached_cost_map_key(model, "bedrock")
    return key is None or not cost_map_key_declared_prices(key)


def bedrock_arn_without_rates(model: str) -> bool:
    if not contains_bedrock_arn(model):
        return False
    key: Final = cached_cost_map_key(model, "bedrock")
    return key is None or not cost_map_key_prices_anything(key)


def base_model_for_pricing(base_model: object) -> str | None:
    return base_model if isinstance(base_model, str) and not unpriced_bedrock_arn(base_model) else None


def billed_base_model(
    model: str | None,
    base_model: str | None,
    custom_llm_provider: str | None,
    custom_pricing: bool | None,
    invoked_model_id: str | None,
    control_plane_endpoint: str | None,
) -> str | None:
    if custom_pricing is True or model is None or base_model_for_pricing(base_model) is not None:
        return base_model
    if get_provider_for_cost_calc(model, custom_llm_provider) != "bedrock":
        return base_model
    from litellm.llms.bedrock.application_inference_profile import found_profile_pricing_models
    from litellm.llms.bedrock.common_utils import BEDROCK_CONVERSE_ROUTE_PREFIX, strip_bedrock_routing_prefix

    profile: Final = strip_bedrock_routing_prefix(model)
    if invoked_model_id is not None and strip_bedrock_routing_prefix(invoked_model_id) != profile:
        return base_model
    spellings: Final = (profile, f"{BEDROCK_CONVERSE_ROUTE_PREFIX}{profile}")
    if any(_bedrock_cost_registration(name) is not None or not unpriced_bedrock_arn(name) for name in spellings):
        return base_model
    priced: Final = (
        candidate
        for candidate in found_profile_pricing_models(profile, control_plane_endpoint)
        if _resolves_to_rates(candidate, "bedrock")
    )
    return next(priced, base_model)


def base_model_pricing_provider(base_model: str, custom_llm_provider: str | None) -> str | None:
    """The provider to price an explicit base_model under, when the deployment's own provider has
    no rates for it (e.g. chatgpt/ subscription rows) but the base model's own row does"""
    if custom_llm_provider is None or _declares_rates(base_model_info_for_cost(base_model, custom_llm_provider)):
        return None
    return base_model_own_pricing_provider(base_model)


def base_model_own_pricing_provider(base_model: str) -> str | None:
    own_model_info: Final = cost_map_model_info(base_model, None)
    if own_model_info is None or not _declares_rates(own_model_info):
        return None
    return own_model_info["litellm_provider"]


def provider_base_model_key(base_model: object, model: object, custom_llm_provider: object) -> str | None:
    """The cost map key of the deployment provider's own row for an explicit base_model when that row
    declares rates, so model info reads the row that billing prices the deployment under"""
    if not isinstance(base_model, str) or not base_model:
        return None
    provider: Final = declared_provider(
        model if isinstance(model, str) else None,
        custom_llm_provider if isinstance(custom_llm_provider, str) else None,
    )
    if provider not in PROVIDERS_WHOSE_ROW_DESCRIBES_AN_UNPREFIXED_BASE_MODEL:
        return None
    key: Final = f"{provider}/{base_model}"
    entry: Final = raw_cost_map_entry(key)
    served_by_provider: Final = entry is not None and cost_map_entry_foreign_provider(entry, provider) is None
    return key if served_by_provider and cost_map_key_prices_anything(key) else None


def subscription_api_rate_model(model: str | None, custom_llm_provider: object) -> str | None:
    if not litellm.price_subscriptions_at_api_rates or model is None:
        return None
    provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else model.partition("/")[0]
    if provider not in SUBSCRIPTION_BACKED_PROVIDERS:
        return None
    api_model: Final = model.removeprefix(f"{provider}/")
    return api_model if base_model_pricing_provider(api_model, provider) is not None else None


def base_model_declares_rates(base_model: str, custom_llm_provider: str | None) -> bool:
    return _declares_rates(base_model_info_for_cost(base_model, custom_llm_provider)) or (
        base_model_pricing_provider(base_model, custom_llm_provider) is not None
    )


def routed_model_pricing_provider(
    request_model: str | None, served_model: str | None, custom_llm_provider: object
) -> str | None:
    if custom_llm_provider != "azure" or request_model is None or served_model is None:
        return None
    if not is_azure_model_router(request_model) or _resolves_to_rates(served_model, "azure"):
        return None
    return "azure_ai" if _resolves_to_rates(served_model, "azure_ai") else None


def pricing_provider_for_cost_candidate(
    candidate_provider: str | None,
    request_provider: str | None,
    current_provider: object,
) -> str | None:
    if candidate_provider != request_provider:
        return candidate_provider
    return current_provider if isinstance(current_provider, str) else None


_AZURE_SERVED_MODEL_HEADER: Final = "x-ms-served-model"
_AZURE_DEPLOYMENT_ROUTES: Final = re.compile(r"^(?:(?:responses|o_series|gpt5_series)/)+")


def _azure_deployment_name(requested_model: str) -> str:
    return _AZURE_DEPLOYMENT_ROUTES.sub("", requested_model.removeprefix("azure/"), count=1)


def _azure_served_model(
    completion_response: object, requested_model: str | None, custom_llm_provider: str | None
) -> str | None:
    """Azure's Responses API answers with the deployment name as ``model`` and names the model that ran in a header."""
    response_model: Final[object] = _get_response_model(completion_response)
    if custom_llm_provider != "azure" or not isinstance(response_model, str) or requested_model is None:
        return None
    deployment: Final = _azure_deployment_name(requested_model)
    if response_model != deployment or any(_resolves_to_rates(name, "azure") for name in {requested_model, deployment}):
        return None
    hidden_params: Final[object] = getattr(completion_response, "_hidden_params", None)
    headers: Final = _str_keyed(_str_keyed(hidden_params).get("headers"))
    return next(
        (
            value
            for name, value in headers.items()
            if name.lower() == _AZURE_SERVED_MODEL_HEADER and isinstance(value, str) and value
        ),
        None,
    )


_STR_KEYED: Final = TypeAdapter(dict[str, object])


def _str_keyed(value: object) -> Mapping[str, object]:
    try:
        return _STR_KEYED.validate_python(value)
    except ValidationError:
        return {}


def invoked_model_id_for_cost(
    optional_params: object,
    logging_obj: LitellmLoggingObject | None,
) -> str | None:
    return get_hidden_str_for_cost_calc(optional_params, "model_id") or recorded_invoked_model_id(
        getattr(logging_obj, "model_call_details", None)
    )


def recorded_invoked_model_id(model_call_details: object) -> str | None:
    """A pass-through call keeps its deployment's ``model_id`` in ``litellm_params`` rather than its optional params."""
    litellm_params: Final = (as_str_mapping(model_call_details) or {}).get("litellm_params")
    return get_hidden_str_for_cost_calc(model_call_details, "model_id") or get_hidden_str_for_cost_calc(
        litellm_params, "model_id"
    )


def select_model_name_for_cost_calc(
    model: str | None,
    completion_response: object | None,
    base_model: str | None = None,
    custom_pricing: bool | None = None,
    custom_llm_provider: str | None = None,
    router_model_id: str | None = None,
    region_name: str | None = None,
    invoked_model_id: str | None = None,
) -> str | None:
    """
    1. If custom pricing is true, return received model name
    2. If base_model is set (e.g. for azure models), return that, unless it is an unpriced Bedrock ARN
    3. If completion response has model set return that, unless only the requested model's cost-map row has rates
    4. Check if model is passed in return that
    """

    return_model: str | None = None
    custom_llm_provider = get_provider_for_cost_calc(model=model, custom_llm_provider=custom_llm_provider)

    completion_response_model: Final = _get_response_model(completion_response)
    hidden_params: Final[dict | None] = getattr(completion_response, "_hidden_params", None)
    requested_model: Final = model or get_hidden_str_for_cost_calc(hidden_params, "litellm_model_name")
    provider_response_model: Final = get_hidden_str_for_cost_calc(
        hidden_params, "provider_response_model"
    ) or _azure_served_model(completion_response, requested_model, custom_llm_provider)
    priced_base_model: Final = base_model_for_pricing(base_model)
    explicit_pricing: Final = custom_pricing is True or priced_base_model is not None
    configured_model: Final = model or (
        completion_response_model if isinstance(completion_response_model, str) else None
    )
    bedrock_model_info: Final = bedrock_pricing_info(
        configured_model, invoked_model_id, custom_llm_provider, explicit_pricing
    )
    bedrock_pricing_model: Final = bedrock_model_info["key"] if bedrock_model_info is not None else None
    priced_from_response: Final = provider_response_model is not None or completion_response_model is not None
    priced_region: Final = (
        get_hidden_str_for_cost_calc(hidden_params, "region_name") or region_name
        if not explicit_pricing and priced_from_response
        else None
    )

    if custom_pricing is True:
        if router_model_id is not None and router_model_id in litellm.model_cost:
            entry: Final = litellm.model_cost[router_model_id]
            if cost_map_entry_prices_anything(entry):
                return_model = router_model_id
            else:
                return_model = model
        else:
            return_model = model

    elif priced_base_model is not None or bedrock_pricing_model is not None:
        return_model = (
            _base_model_without_nested_provider(priced_base_model, custom_llm_provider)
            if priced_base_model is not None
            else bedrock_pricing_model
        )

    elif provider_response_model is not None:
        return _served_or_priced_requested_model(
            provider_response_model, requested_model, custom_llm_provider, priced_region
        )

    elif completion_response_model is None and hidden_params is not None:
        if hidden_params.get("model", None) is not None and len(hidden_params["model"]) > 0:
            return_model = hidden_params.get("model", model)

    if return_model is None and completion_response_model is not None:
        return _served_or_priced_requested_model(
            completion_response_model, requested_model, custom_llm_provider, priced_region
        )

    if return_model is None and model is not None:
        return_model = model

    if return_model is None:
        return None
    return _cost_map_model_name(return_model, custom_llm_provider, priced_region)


_select_model_name_for_cost_calc = select_model_name_for_cost_calc


def _cost_map_model_name(model: str, custom_llm_provider: str | None, region_name: str | None) -> str:
    if custom_llm_provider is None or _model_contains_known_llm_provider(model):
        return model
    provider_prefix: Final = custom_llm_provider if region_name is None else f"{custom_llm_provider}/{region_name}"
    return _strip_unregistered_leading_segments(f"{provider_prefix}/{model}", region_name)


def declared_cost_map_pricing(key: str, model: str, custom_llm_provider: str | None) -> Mapping[str, object]:
    entry: Final = raw_cost_map_entry(key)
    if entry is None:
        return unmapped_model_generalization(model, custom_llm_provider) or MappingProxyType({})
    fill_missing: Final = mapped_model_fill_missing(key, entry)
    return entry if fill_missing is None else MappingProxyType({**fill_missing, **entry})


def _resolves_to_rates(model: str, custom_llm_provider: str | None) -> bool:
    key: Final = cached_cost_map_key(model, custom_llm_provider)
    return key is not None and cost_map_entry_prices_anything(
        declared_cost_map_pricing(key, model, custom_llm_provider)
    )


def _base_model_without_nested_provider(base_model: str, custom_llm_provider: str | None) -> str:
    provider, _, rest = base_model.partition("/")
    nested_provider, _, name = rest.partition("/")
    nests_a_provider: Final = provider in LlmProvidersSet and nested_provider in LlmProvidersSet and bool(name)
    if not nests_a_provider or _resolves_to_rates(base_model, custom_llm_provider):
        return base_model
    unnested: Final = f"{provider}/{name}"
    return unnested if _resolves_to_rates(unnested, custom_llm_provider) else base_model


def _served_or_priced_requested_model(
    served_model: str, requested_model: str | None, custom_llm_provider: str | None, priced_region: str | None
) -> str:
    served: Final = _cost_map_model_name(served_model, custom_llm_provider, priced_region)
    if requested_model is None:
        return served
    requested: Final = _cost_map_model_name(requested_model, custom_llm_provider, None)
    if served in (requested, requested.partition("/")[2]):
        return served
    pricing_provider: Final = get_provider_for_cost_calc(requested, custom_llm_provider)
    requested_sets_the_price: Final = _is_bedrock_cross_region_profile_of(
        requested_model, served_model, pricing_provider
    ) or _is_fireworks_router(requested_model, requested, pricing_provider)
    if requested_sets_the_price and _resolves_to_rates(requested, pricing_provider):
        return requested
    if _resolves_to_rates(served, pricing_provider):
        return served
    return requested if _resolves_to_rates(requested, pricing_provider) else served


def _is_fireworks_router(requested_model: str, cost_map_name: str, custom_llm_provider: str | None) -> bool:
    if custom_llm_provider != "fireworks_ai":
        return False
    if "/routers/" in f"/{requested_model}":
        return True
    router: Final = resolve_fireworks_resource_name(requested_model)
    return "/routers/" in f"/{router}" and resolve_fireworks_resource_name(cost_map_name) == router


def _is_bedrock_cross_region_profile_of(profile: str, served_model: str, custom_llm_provider: str | None) -> bool:
    if custom_llm_provider != "bedrock":
        return False
    from litellm.llms.bedrock.common_utils import (
        get_bedrock_cross_region_inference_regions,
        strip_bedrock_routing_prefix,
    )

    region, _, profiled_model = strip_bedrock_routing_prefix(profile).partition(".")
    return (
        region in get_bedrock_cross_region_inference_regions()
        and strip_bedrock_routing_prefix(served_model) == profiled_model
    )


def _strip_unregistered_leading_segments(model: str, region_name: str | None) -> str:
    """Resolve a provider-prefixed slash alias like "vertex_ai/vertex/claude-opus-5" to the
    registered cost key ("vertex_ai/claude-opus-5"), keeping the model unchanged when it already
    resolves downstream (custom-priced router ids) or no stripped candidate is registered (#38069)."""
    segments: Final = model.split("/")
    if "/".join(segments[1:]) in litellm.model_cost:
        return model
    head_len: Final = 2 if region_name is not None and len(segments) > 2 and segments[1] == region_name else 1
    head: Final = "/".join(segments[:head_len])
    tail: Final = segments[head_len:]
    strippable: Final = next((index for index, segment in enumerate(tail) if segment in LlmProvidersSet), len(tail))
    candidates: Final = (f"{head}/{'/'.join(tail[start:])}" for start in range(min(strippable, len(tail) - 1) + 1))
    return next((candidate for candidate in candidates if candidate in litellm.model_cost), model)


def _model_contains_known_llm_provider(model: str) -> bool:
    """
    Check if the model contains a known llm provider
    """
    _provider_prefix: Final = model.split("/")[0]
    return _provider_prefix in LlmProvidersSet


LOGGED_LITELLM_PARAMS: Final = TypeAdapter(Mapping[str, object])


def configured_search_cost_per_query(litellm_logging_obj: LitellmLoggingObject | None) -> float | None:
    logged_params: Final = getattr(litellm_logging_obj, "litellm_params", None)
    if logged_params is None:
        return None
    cost_per_query: Final = LOGGED_LITELLM_PARAMS.validate_python(logged_params).get("input_cost_per_query")
    return float(cost_per_query) if isinstance(cost_per_query, (int, float)) else None


def response_api_base(completion_response: object) -> str | None:
    return get_hidden_str_for_cost_calc(attribute_or_none(completion_response, "_hidden_params"), "api_base")


def _logged_api_base(litellm_logging_obj: LitellmLoggingObject | None) -> str | None:
    logged_params: Final = getattr(litellm_logging_obj, "litellm_params", None)
    if not isinstance(logged_params, Mapping):
        return None
    api_base: Final = LOGGED_LITELLM_PARAMS.validate_python(logged_params).get("api_base")
    return api_base if isinstance(api_base, str) and api_base else None


def request_api_base(litellm_logging_obj: LitellmLoggingObject | None, response_api_base: str | None) -> str | None:
    return _logged_api_base(litellm_logging_obj) or response_api_base


def request_api_key(litellm_logging_obj: LitellmLoggingObject | None) -> str | None:
    api_key: Final = getattr(litellm_logging_obj, "model_info_api_key", None)
    return api_key if isinstance(api_key, str) and _logged_api_base(litellm_logging_obj) else None


def model_info_with_rates(model_info: Mapping[str, object], rates: Mapping[str, object]) -> ModelInfo:
    return cast(ModelInfo, {**model_info, **rates})  # cast-ok: the rates override same-named ModelInfo fields


def deployment_model_info(
    litellm_logging_obj: LitellmLoggingObject | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
) -> ModelInfo | None:
    if not custom_pricing:
        return None
    registered_deployment_info: Final = raw_cost_map_entry(router_model_id) if router_model_id is not None else None
    if registered_deployment_info is not None:
        return cast(ModelInfo, registered_deployment_info)
    if litellm_logging_obj is None:
        return None
    litellm_params: Final = litellm_logging_obj.litellm_params
    if not litellm_params:
        return None
    return next(
        (
            model_info
            for metadata_key in ("metadata", "litellm_metadata")
            if isinstance(metadata := litellm_params.get(metadata_key), Mapping)
            and (model_info := metadata.get("model_info")) is not None
        ),
        None,
    )


_CostCandidate: TypeAlias = tuple[str | None, str | None]


def _is_unpriced_generalized_candidate(candidate: _CostCandidate) -> bool:
    model, pricing_provider = candidate
    if model is None:
        return False
    rule_info: Final = unmapped_model_generalization(model, pricing_provider)
    return rule_info is not None and not cost_map_entry_prices_anything(rule_info)


def ai21_catalog_candidates(
    candidates: tuple[_CostCandidate, ...], request_provider: str | None, completion_response: object | None
) -> tuple[_CostCandidate, ...]:
    """AI21 calls route as ``ai21_chat`` while every AI21 catalog row is priced under ``ai21``. These candidates are
    tried only after every ``ai21_chat`` candidate missed, so registered ``ai21_chat`` and provider-less prices win and
    discounts, margins and the cost breakdown keep the ``ai21_chat`` request provider."""
    hidden_params: Final[object] = getattr(completion_response, "_hidden_params", None)
    hidden_provider: Final = get_hidden_str_for_cost_calc(hidden_params, "custom_llm_provider")
    possible_providers: Final = (
        (request_provider, hidden_provider)
        if request_provider is not None or hidden_provider is not None
        else tuple(get_provider_for_cost_calc(model) for model, _ in candidates)
    )
    if "ai21_chat" not in possible_providers:
        return ()
    ai21_models: Final = (model.removeprefix("ai21_chat/") for model, _ in candidates if model is not None)
    return tuple((model, "ai21") for model in ai21_models if _resolves_to_numeric_rates(model, "ai21"))


def _resolves_to_numeric_rates(model: str, custom_llm_provider: str) -> bool:
    key: Final = cached_cost_map_key(model, custom_llm_provider)
    if key is None:
        return False
    entry: Final = declared_cost_map_pricing(key, model, custom_llm_provider)
    scalar_rates: Final = tuple(
        value for field, value in entry.items() if field != "tiered_pricing" and _is_rate_field(field)
    )
    return cost_map_entry_prices_anything(entry) and all(
        value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)) for value in scalar_rates
    )


def priced_candidates_before_unpriced_rules(candidates: tuple[_CostCandidate, ...]) -> tuple[_CostCandidate, ...]:
    unpriced: Final = tuple(_is_unpriced_generalized_candidate(candidate) for candidate in candidates)
    return (
        *(candidate for candidate, is_unpriced in zip(candidates, unpriced, strict=True) if not is_unpriced),
        *(candidate for candidate, is_unpriced in zip(candidates, unpriced, strict=True) if is_unpriced),
    )


def raw_cost_map_entry(key: str) -> Mapping[str, object] | None:
    raw_entry: Final = litellm.model_cost.get(key)
    return raw_entry if isinstance(raw_entry, Mapping) else None


def serving_provider(completion_response: object, model: str | None) -> str | None:
    return get_hidden_str_for_cost_calc(
        getattr(completion_response, "_hidden_params", None), "custom_llm_provider"
    ) or get_provider_for_cost_calc(model or _get_response_model(completion_response))


_ROW_IDENTITY_FIELDS: Final = frozenset({"key", "litellm_provider", "mode"})


def _without_inherited_fields(info: ModelInfoBase, entry: Mapping[str, object]) -> ModelInfoBase:
    """``info`` without what a catalog row of the same name lent it, which a deployment with an id of its own never gets."""
    registered: Final = entry.registered_fields if isinstance(entry, AliasedCostEntry) else frozenset[str]()
    if not registered:
        return info
    kept: Final = registered | _ROW_IDENTITY_FIELDS
    return cast(  # cast-ok: the fields are the ones info has, each holding its own value or None
        ModelInfoBase, {field: value if field in kept else None for field, value in info.items()}
    )


def _rates_by_origin(entry: Mapping[str, object]) -> tuple[frozenset[str], frozenset[str]]:
    """The rate fields a registration set on ``entry``, then the ones a catalog row of the same name lent it."""
    registered: Final = entry.registered_fields if isinstance(entry, AliasedCostEntry) else frozenset[str]()
    rates: Final = frozenset(field for field, value in entry.items() if value is not None and _is_rate_field(field))
    return (rates & registered, rates - registered) if registered else (rates, frozenset())


def deployment_rates_by_origin(
    router_model_id: str | None, custom_pricing: bool | None
) -> tuple[frozenset[str], frozenset[str]]:
    """The rate fields under ``router_model_id``, split into those the deployment set and those the catalog set."""
    entry: Final = (
        raw_cost_map_entry(router_model_id) if custom_pricing is True and router_model_id is not None else None
    )
    return _rates_by_origin(entry) if entry is not None else (frozenset(), frozenset())


def foreign_deployment_model_info(
    router_model_id: str | None, custom_pricing: bool | None, request_provider: str | None
) -> ModelInfo | None:
    """The deployment's registered row, when looking its id up by name under ``request_provider`` would miss that row:
    the row names another provider, or the catalog has a ``<request_provider>/<id>`` row that is found first."""
    if custom_pricing is not True or router_model_id is None:
        return None
    entry: Final = raw_cost_map_entry(router_model_id)
    if entry is None:
        return None
    own_rates, inherited_rates = _rates_by_origin(entry)
    if not own_rates:
        return None
    names_request_provider: Final = cost_map_entry_foreign_provider(entry, request_provider) is None
    if (
        names_request_provider
        and cached_cost_map_key(router_model_id, request_provider) == router_model_id
        and not inherited_rates
    ):
        return None
    info: Final = registered_row_model_info(router_model_id, request_provider)
    if isinstance(info, ModelInfoLookupMiss):
        return None
    return ModelInfo(**_without_inherited_fields(info, entry), supported_openai_params=None)


def own_provider_row(row: ModelInfo | None, request_provider: str | None) -> ModelInfo | None:
    """``row`` when it belongs to the call's provider, so that provider's own pricing rules apply to it."""
    return row if row is not None and cost_map_entry_foreign_provider(row, request_provider) is None else None


def pricing_entry_for_cost_calc(
    model: str | None,
    completion_response: object | None,
    custom_llm_provider: str | None,
    custom_pricing: bool | None,
    base_model: str | None,
    router_model_id: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    invoked_model_id: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> tuple[str, Mapping[str, object]] | None:
    invoked: Final = invoked_model_id or invoked_model_id_for_cost(None, litellm_logging_obj)
    deployment_entry: Final = deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id)
    deployment_key: Final = router_model_id or model
    if deployment_entry is not None and deployment_key is not None:
        return deployment_key, deployment_entry
    selected_model: Final = select_model_name_for_cost_calc(
        model=model,
        completion_response=completion_response,
        base_model=base_model,
        custom_pricing=custom_pricing,
        custom_llm_provider=custom_llm_provider,
        router_model_id=router_model_id,
        region_name=region_name,
        invoked_model_id=invoked,
    )
    bedrock_model_info: Final = bedrock_pricing_info(
        model or _get_response_model(completion_response),
        invoked,
        get_provider_for_cost_calc(model, custom_llm_provider),
        custom_pricing is True or base_model_for_pricing(base_model) is not None,
    )
    if bedrock_model_info is not None:
        key: Final = bedrock_model_info["key"]
        declared_pricing: Final = declared_cost_map_pricing(key, model or key, custom_llm_provider)
        registration: Final = _bedrock_cost_registration(model)
        declared_keys: Final = frozenset(declared_pricing) | (
            frozenset(registration[1]) if registration is not None else frozenset[str]()
        )
        selected_entry: Final[Mapping[str, object]] = bedrock_model_info
        return key, MappingProxyType({name: value for name, value in selected_entry.items() if name in declared_keys})
    candidates: Final = (selected_model, _get_response_model(completion_response), model)
    served_from: Final = request_api_base(litellm_logging_obj, response_api_base(completion_response)) or api_base
    served_with: Final = request_api_key(litellm_logging_obj) or api_key
    lookups: Final = (
        cost_map_model_info(name, custom_llm_provider, served_from, served_with) for name in candidates if name
    )
    resolved: Final = next(
        (info for info in lookups if info),
        None,
    )
    if resolved is None:
        return None
    return resolved["key"], declared_cost_map_pricing(resolved["key"], model or resolved["key"], custom_llm_provider)
