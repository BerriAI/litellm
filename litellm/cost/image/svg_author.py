import re
from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.constants import SVG_AUTHOR_DEPLOYMENT_METADATA_KEY
from litellm.types.images.main import ImageSVGAuthorDeployment
from litellm.types.utils import ImageResponse

_LOGGED_PARAMS: Final = TypeAdapter(Mapping[str, object])
_SVG_AUTHOR_DEPLOYMENTS: Final = TypeAdapter(tuple[ImageSVGAuthorDeployment, ...])


def svg_author_deployment_of(logging_obj: object, response: ImageResponse) -> ImageSVGAuthorDeployment | None:
    logged_params: Final[object] = getattr(logging_obj, "litellm_params", None)
    svg_usage: Final = response.svg_usage
    if logged_params is None or svg_usage is None:
        return None
    return svg_author_deployment_in(logged_params, svg_usage.model)


def svg_authoring_model_cost(
    response: object, custom_llm_provider: object, logged_params: object
) -> tuple[tuple[str, float], ...]:
    """The model OpenAI ran to write an image response's SVG, with what it cost, priced the way the request was."""
    from litellm.cost.image.providers.openai import svg_authoring_token_costs

    svg_usage: Final = response.svg_usage if isinstance(response, ImageResponse) else None
    if svg_usage is None:
        return ()
    token_costs: Final = svg_authoring_token_costs(
        svg_usage,
        custom_llm_provider if isinstance(custom_llm_provider, str) else None,
        svg_author_deployment_in(logged_params, svg_usage.model),
    )
    cost: Final = 0.0 if token_costs is None else sum(token_costs)
    return ((svg_usage.model, cost),) if cost > 0 else ()


def svg_author_deployment_in(logged_params: object, author_model: str) -> ImageSVGAuthorDeployment | None:
    """The stamped deployment of the svg author that ran, when it bills to the image deployment's account."""
    params: Final = _metadata_bucket(logged_params)
    buckets: Final = tuple(_metadata_bucket(params.get(key)) for key in ("metadata", "litellm_metadata"))
    stamps: Final = next(
        (
            _stamps_in(bucket[SVG_AUTHOR_DEPLOYMENT_METADATA_KEY])
            for bucket in buckets
            if bucket.get(SVG_AUTHOR_DEPLOYMENT_METADATA_KEY) is not None
        ),
        (),
    )
    served_by: Final = next(
        (served for bucket in buckets if (served := _metadata_bucket(bucket.get("model_info"))).get("id")), None
    )
    served_ids: Final[tuple[object, ...]] = (
        () if served_by is None else (served_by.get("id"), served_by.get("original_model_id"))
    )
    ran: Final = tuple(stamp for stamp in stamps if is_snapshot_of(author_model, stamp.provider_model))
    return next((stamp for stamp in ran if any(i in stamp.image_deployment_ids for i in served_ids)), None)


def is_snapshot_of(reported_model: str, provider_model: str) -> bool:
    return re.fullmatch(rf"{re.escape(provider_model)}(-\d{{4}}-\d{{2}}-\d{{2}})?", reported_model) is not None


def _stamps_in(value: object) -> tuple[ImageSVGAuthorDeployment, ...]:
    try:
        return _SVG_AUTHOR_DEPLOYMENTS.validate_python(value)
    except ValidationError:
        return ()


def _metadata_bucket(value: object) -> Mapping[str, object]:
    return _LOGGED_PARAMS.validate_python(value) if isinstance(value, Mapping) else {}
