from collections.abc import Mapping
from typing import Final, SupportsFloat, SupportsIndex

from typing_extensions import Buffer

from litellm._logging import verbose_logger
from litellm.types.utils import (
    DataResidency,
    ModelInfo,
    Usage,
)

_VALID_DATA_RESIDENCIES: Final = frozenset(r.value for r in DataResidency)


def get_regional_uplift_multiplier(model_info: ModelInfo, data_residency: str | None) -> float:
    """
    Resolve the per-model regional-processing uplift multiplier for a given
    data-residency region.

    OpenAI applies a flat percentage uplift (e.g. +10%) on all token costs for
    requests served from a regionalized hostname (eu./us.api.openai.com). The
    multiplier is stored on the model entry as
    ``regional_processing_uplift_multiplier_<region>`` (e.g. 1.10).

    Returns 1.0 (no uplift) when ``data_residency`` is ``None`` or when the
    model has no multiplier configured for the given region.
    """
    if data_residency is None:
        return 1.0
    residency: Final = data_residency.lower()
    if residency not in _VALID_DATA_RESIDENCIES:
        return 1.0
    multiplier: Final[object] = model_info.get(f"regional_processing_uplift_multiplier_{residency}")
    if multiplier is None:
        return 1.0
    if not isinstance(multiplier, (str, Buffer, SupportsFloat, SupportsIndex)):
        verbose_logger.error(
            "Invalid regional_processing_uplift_multiplier_%s for model (got %s); defaulting to 1.0",
            residency,
            type(multiplier).__name__,
        )
        return 1.0
    try:
        return float(multiplier)
    except (TypeError, ValueError):
        verbose_logger.exception(
            "Invalid regional_processing_uplift_multiplier_%s for model; defaulting to 1.0",
            residency,
        )
        return 1.0


_get_regional_uplift_multiplier = get_regional_uplift_multiplier


def get_fedramp_uplift_multiplier(model_info: ModelInfo, data_residency: str | None) -> float:
    """
    Resolve the per-model uplift multiplier for the OpenAI FedRAMP endpoint.

    OpenAI applies a flat percentage uplift (e.g. +10%) on all token costs for
    requests served from gov.api.openai.com. The multiplier is stored on the
    model entry as ``fedramp_uplift_multiplier`` (e.g. 1.10).

    Returns 1.0 (no uplift) unless ``data_residency`` is ``"fedramp"`` and the
    model has a multiplier configured.
    """
    if data_residency is None or data_residency.lower() != DataResidency.FEDRAMP.value:
        return 1.0
    multiplier: Final = model_info.get("fedramp_uplift_multiplier")
    if multiplier is None:
        return 1.0
    try:
        return float(multiplier)
    except (TypeError, ValueError):
        verbose_logger.exception("Invalid fedramp_uplift_multiplier for model; defaulting to 1.0")
        return 1.0


def get_vertex_regional_endpoint_uplift(model_info: Mapping[str, object], vertex_location: str | None) -> float:
    """
    Resolve the per-model uplift multiplier for Vertex AI non-global (regional and
    multi-region) endpoints.

    Google prices every non-global endpoint at a flat premium over the global
    endpoint (e.g. 1.10 = +10%) on all token types for the models that carry
    regional pricing. The multiplier is stored on the model entry as
    ``regional_endpoint_uplift_multiplier``.

    Returns 1.0 (no uplift) when ``vertex_location`` is ``None`` or ``"global"``,
    or when the model has no multiplier configured.
    """
    if vertex_location is None or vertex_location.lower() == "global":
        return 1.0
    multiplier: Final = model_info.get("regional_endpoint_uplift_multiplier")
    if multiplier is None:
        return 1.0
    try:
        return float(multiplier)  # pyright: ignore[reportArgumentType]  # pricing multiplier is external model data
    except (TypeError, ValueError):
        verbose_logger.exception(
            "Invalid regional_endpoint_uplift_multiplier for model; defaulting to 1.0",
        )
        return 1.0


def token_rate_uplift(model_info: ModelInfo, *, data_residency: str | None, vertex_location: str | None) -> float:
    """The price uplift of the regional or FedRAMP OpenAI host or non-global Vertex location a request is sent to,
    applied to every per-token rate."""
    return (
        get_regional_uplift_multiplier(model_info, data_residency)
        * get_fedramp_uplift_multiplier(model_info, data_residency)
        * get_vertex_regional_endpoint_uplift(model_info, vertex_location)
    )


def get_provider_specific_geo_multiplier(model_info: ModelInfo, usage: Usage) -> float:
    """
    Resolve the provider-specific regional pricing multiplier for the geo the
    request was served from (``usage.inference_geo``), e.g. Anthropic's ``us: 1.1``
    stored under ``provider_specific_entry``. The regional surcharge applies to
    every token type, so per-type cost breakdowns must scale by it too.

    Returns 1.0 when the request was served globally or the model carries no
    multiplier for the geo.
    """
    inference_geo: Final = getattr(usage, "inference_geo", None)
    if not isinstance(inference_geo, str) or inference_geo.lower() in ("global", "not_available"):
        return 1.0
    provider_specific_entry: Final[dict[str, float]] = model_info.get("provider_specific_entry") or {}
    return float(provider_specific_entry.get(inference_geo.lower(), 1.0))


def get_provider_specific_speed_multiplier(model_info: ModelInfo, usage: Usage) -> float:
    provider_specific_entry: Final = model_info.get("provider_specific_entry")
    if getattr(usage, "speed", None) != "fast" or not provider_specific_entry:
        return 1.0
    return float(provider_specific_entry.get("fast", 1.0))
