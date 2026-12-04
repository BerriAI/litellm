"""The error router-core's ``enforce_model_rate_limits`` refusal raises on the Python host."""

from collections.abc import Mapping, MutableMapping
from typing import Final

import httpx

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.router import RouterErrors


def model_rate_limit_error(
    step: Mapping[str, object], deployment: Mapping[str, object] | None
) -> litellm.RateLimitError:
    """The ``RateLimitError`` ``ModelRateLimitingCheck`` raised for a deployment past a limit: tried
    again once the limit's window starts over."""
    deployment_id: Final = str(step.get("error_model"))
    detail: Final = str(step.get("error_detail"))
    configured: Final = deployment or {}
    params: Final = as_str_mapping(configured.get("litellm_params")) or {}
    model_group: Final = configured.get("model_name", "")
    return litellm.RateLimitError(
        message=detail,
        llm_provider="",
        model=str(params.get("model")),
        response=httpx.Response(
            status_code=429,
            content=f"{RouterErrors.user_defined_ratelimit_error.value} {detail}. id={deployment_id}, model_group={model_group}",
            headers={"retry-after": str(step.get("error_retry_after"))},
            request=httpx.Request(method="model_rate_limit_check", url="https://github.com/BerriAI/litellm"),
        ),
    )


def name_refused_deployment(request: Mapping[str, object], deployment: Mapping[str, object] | None) -> None:
    """Put the refused deployment's ``model_info`` on the request's metadata, where shaping the
    attempt would have put it, so the proxy names it in ``x-litellm-model-id``."""
    model_info: Final = (deployment or {}).get("model_info")
    if model_info is None:
        return
    for field in ("litellm_metadata", "metadata"):
        bucket = request.get(field)
        if isinstance(bucket, MutableMapping):
            bucket["model_info"] = model_info
