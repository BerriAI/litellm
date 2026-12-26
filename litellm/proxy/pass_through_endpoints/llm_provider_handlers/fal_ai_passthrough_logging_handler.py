from collections.abc import Mapping, Sequence
from typing import Final
from urllib.parse import urlparse

import httpx

import litellm
from litellm.constants import USAGE_ONLY_SETTLEMENT_KEY
from litellm.cost.image.providers.fal_ai import (
    fal_ai_job_endpoint,
    fal_ai_passthrough_cost,
    fal_ai_passthrough_result_cost,
    fal_ai_queue_base,
)
from litellm.proxy.pass_through_endpoints.provider_bills import Bill, Reply
from litellm.types.utils import ImageObject, ImageResponse

FAL_AI_PROVIDER: Final[str] = litellm.LlmProviders.FAL_AI.value


def _url_parts(value: object) -> tuple[Mapping[str, object], ...]:
    if isinstance(value, Mapping):
        return (value,) if isinstance(value.get("url"), str) else ()
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(item for item in value if isinstance(item, Mapping) and isinstance(item.get("url"), str))
    return ()


def _upstream_path(url_route: str) -> str:
    base_path: Final = httpx.URL(fal_ai_queue_base()).path.strip("/")
    raw_path: Final = urlparse(url_route).path.strip("/")
    return raw_path.removeprefix(f"{base_path}/") if base_path else raw_path


class FalAIPassthroughLoggingHandler:
    @staticmethod
    def is_fal_ai_route(url_route: str, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == FAL_AI_PROVIDER


def fal_ai_bill(reply: Reply) -> Bill:
    upstream_path: Final = _upstream_path(reply.url)
    job: Final = fal_ai_job_endpoint(upstream_path)
    app: Final = upstream_path if job is None else job.app
    settles_job: Final = reply.logging_obj.model_call_details.get(USAGE_ONLY_SETTLEMENT_KEY) is True
    submitted_model: Final = reply.request_body.get("model")
    model: Final = submitted_model if settles_job and isinstance(submitted_model, str) else app
    response: Final = ImageResponse(
        data=tuple(
            ImageObject(url=url)
            for value in reply.body.values()
            for part in _url_parts(value)
            if isinstance((url := part.get("url")), str)
        )
    )
    cost: Final = (
        fal_ai_passthrough_cost(model, reply.request_body)
        if job is None
        else fal_ai_passthrough_result_cost(app, reply.headers)
        if settles_job and job.is_result
        else None
    )
    return Bill(response=response, model=model, cost=cost)
