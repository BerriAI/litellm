"""
Utils used for litellm.ahealth_check()
"""

from collections.abc import Callable, Mapping
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm._lazy_imports import resolve_lazy_attribute

if TYPE_CHECKING:
    from litellm.types.decisions import DecisionsCallParams
    from litellm.types.extraction import ExtractionCallParams

    DECISIONS_CALL_PARAMS: Final[TypeAdapter[DecisionsCallParams]]
    EXTRACTION_CALL_PARAMS: Final[TypeAdapter[ExtractionCallParams]]

OPTIONAL_STR: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)


@cache
def _decisions_call_params() -> "TypeAdapter[DecisionsCallParams]":
    from litellm.types.decisions import DecisionsCallParams

    return TypeAdapter(DecisionsCallParams)


@cache
def _extraction_call_params() -> "TypeAdapter[ExtractionCallParams]":
    from litellm.types.extraction import ExtractionCallParams

    return TypeAdapter(ExtractionCallParams)


_ADAPTERS_BUILT_ON_FIRST_USE: Final[Mapping[str, Callable[[], object]]] = MappingProxyType(
    {"DECISIONS_CALL_PARAMS": _decisions_call_params, "EXTRACTION_CALL_PARAMS": _extraction_call_params}
)


def __getattr__(name: str) -> object:
    build: Final = _ADAPTERS_BUILT_ON_FIRST_USE.get(name)
    return resolve_lazy_attribute(__name__, name) if build is None else build()


def _filter_model_params(model_params: dict) -> dict:
    """Remove 'messages' param from model params."""
    return {k: v for k, v in model_params.items() if k != "messages"}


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
