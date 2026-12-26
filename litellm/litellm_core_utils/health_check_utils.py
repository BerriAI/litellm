"""
Utils used for litellm.ahealth_check()
"""

from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.types.decisions import DecisionsCallParams
from litellm.types.extraction import ExtractionCallParams
from litellm.types.utils import CustomPricingLiteLLMParams

DECISIONS_CALL_PARAMS: Final[TypeAdapter[DecisionsCallParams]] = TypeAdapter(DecisionsCallParams)
EXTRACTION_CALL_PARAMS: Final[TypeAdapter[ExtractionCallParams]] = TypeAdapter(ExtractionCallParams)
OPTIONAL_STR: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_PARAMS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _filter_model_params(model_params: dict) -> dict:
    """Remove 'messages' param from model params."""
    return {k: v for k, v in model_params.items() if k != "messages"}


def decisions_probe_params(model_params: object) -> Mapping[str, object]:
    """A health probe checks that the deployment answers, so it sends none of the deployment's own prices as the
    request's."""
    return {
        key: value
        for key, value in _PARAMS.validate_python(model_params).items()
        if key != "messages" and key not in CustomPricingLiteLLMParams.model_fields
    }


def create_health_check_response(response_headers: Mapping[str, object]) -> dict[str, object]:
    response: Final[dict[str, object]] = {}

    if response_headers.get("x-ratelimit-remaining-requests", None) is not None:  # not provided for dall-e requests
        response["x-ratelimit-remaining-requests"] = response_headers["x-ratelimit-remaining-requests"]

    if response_headers.get("x-ratelimit-remaining-tokens", None) is not None:
        response["x-ratelimit-remaining-tokens"] = response_headers["x-ratelimit-remaining-tokens"]

    if response_headers.get("x-ms-region", None) is not None:
        response["x-ms-region"] = response_headers["x-ms-region"]
    return response


_create_health_check_response = create_health_check_response
