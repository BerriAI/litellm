from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.types.utils import ModelResponse, ServiceTier, StandardLoggingPayload, Usage

# Tiers a caller may name in a request, across the providers that accept the
# parameter: OpenAI ("auto", "default", "flex", "priority", "scale"), Bedrock
# ("auto", "default", "flex", "priority", "reserved", "standard", "standard_only"),
# Groq (a subset of OpenAI's), Anthropic ("auto", "standard_only") and Vertex,
# which maps "default" to "standard". Bounds the caller-controlled requested tier
# wherever it is recorded. Derived from ``ServiceTier`` so a tier added there for
# cost calculation cannot go missing here.
KNOWN_REQUEST_SERVICE_TIERS: Final = frozenset(
    tuple(tier.value for tier in ServiceTier) + ("batch", "default", "reserved", "scale", "standard", "standard_only")
)

GEMINI_TRAFFIC_TYPE_SERVICE_TIERS: Final[Mapping[str, str]] = MappingProxyType(
    {"ON_DEMAND_PRIORITY": "priority", "ON_DEMAND_FLEX": "flex", "FLEX": "flex", "BATCH": "flex"}
)

PERFORMANCE_CONFIG_LATENCY_FIELD: Final = "performance_config_latency"
OPTIMIZED_LATENCY: Final = "optimized"
LATENCY_OPTIMIZED_SERVICE_TIER: Final = "latency_optimized"
BILLING_ONLY_PROVIDER_FIELDS: Final = frozenset({PERFORMANCE_CONFIG_LATENCY_FIELD})


def with_logged_served_latency(response: ModelResponse, logging_obj: object) -> ModelResponse:
    latency: Final = getattr(logging_obj, "served_performance_latency", None)
    if not isinstance(latency, str) or not latency:
        return response
    set_hidden_param(response, "provider_specific_fields", {PERFORMANCE_CONFIG_LATENCY_FIELD: latency})
    return response


def _json_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def get_served_service_tier(standard_logging_payload: StandardLoggingPayload) -> str | None:
    """
    The tier the provider reports it actually served the request on.

    Providers report it either at the top level of the response (OpenAI, Bedrock,
    Groq) or on the usage object (Anthropic).
    """
    response: Final = _json_object(standard_logging_payload.get("response"))
    usage_object: Final = _json_object(standard_logging_payload.get("metadata", {}).get("usage_object"))

    served_candidates: Final[tuple[object, ...]] = (
        response.get("service_tier") if response is not None else None,
        usage_object.get("service_tier") if usage_object is not None else None,
    )
    return next((tier for tier in served_candidates if isinstance(tier, str) and tier), None)


def usage_with_service_tier(usage: Usage, service_tier: str | None) -> Usage:
    return usage if service_tier is None else usage.model_copy(update={"service_tier": service_tier})


def normalize_requested_service_tier(requested_tier: object) -> str | None:
    if isinstance(requested_tier, str) and requested_tier.lower() in KNOWN_REQUEST_SERVICE_TIERS:
        return requested_tier.lower()
    return None


def get_requested_service_tier(standard_logging_payload: StandardLoggingPayload) -> str | None:
    """
    The tier the caller asked for, as sent to the provider.

    The value is caller-controlled and survives param mapping even where the
    provider then drops it (Groq for an unrecognized tier, Bedrock for one it
    cannot serve under ``drop_params``), so it is only reported when it names a
    known tier, in lowercase since Bedrock takes any case.
    """
    model_parameters: Final = _json_object(standard_logging_payload.get("model_parameters"))
    requested_tier: Final = model_parameters.get("service_tier") if model_parameters is not None else None
    return normalize_requested_service_tier(requested_tier)


def get_service_tier_from_standard_logging_payload(
    standard_logging_payload: StandardLoggingPayload,
) -> str | None:
    """
    Resolve the service tier a request ran on, for the Prometheus ``service_tier`` label.

    The tier the provider actually served wins over the tier the caller asked for,
    so latency and spend stay segmentable when the request said ``auto`` and the
    provider picked the concrete tier.

    The requested tier is the fallback when the provider reports no served
    tier. Values the provider itself reports are not caller-controlled and
    stay unrestricted, so a tier a provider adds later is still labelled
    correctly.
    """
    served_tier: Final = get_served_service_tier(standard_logging_payload)
    if served_tier is not None:
        return served_tier

    return get_requested_service_tier(standard_logging_payload)
