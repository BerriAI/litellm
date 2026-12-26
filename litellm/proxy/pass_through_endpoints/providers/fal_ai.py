from collections.abc import Mapping
from typing import Final

import httpx

from litellm.cost.image.providers.fal_ai import (
    fal_ai_job_endpoint,
    fal_ai_passthrough_bills_from_result,
    fal_ai_passthrough_cost,
    fal_ai_queue_base,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.fal_ai_passthrough_logging_handler import fal_ai_bill
from litellm.proxy.pass_through_endpoints.provider_bills import Reads
from litellm.proxy.pass_through_endpoints.provider_pass_through import (
    BuiltRequest,
    IncomingRequest,
    ProviderPassThrough,
    Refused,
    url_under,
)
from litellm.types.utils import LlmProviders


def fal_ai_target(endpoint: str) -> httpx.URL:
    return url_under(fal_ai_queue_base(), "/" + endpoint.lstrip("/"))


def fal_ai_key_headers(api_key: str) -> Mapping[str, str]:
    return {"Authorization": f"Key {api_key}"}


def _endpoint_sent(target: httpx.URL) -> str:
    base_url: Final = httpx.URL(fal_ai_queue_base())
    base_path: Final = base_url.copy_with(path=base_url.path).raw_path.partition(b"?")[0].decode("ascii").strip("/")
    path: Final = target.raw_path.partition(b"?")[0].decode("ascii").lstrip("/")
    return path.removeprefix(f"{base_path}/") if base_path else path


def _has_price(endpoint: str, body: Mapping[str, object]) -> bool:
    return (
        fal_ai_job_endpoint(endpoint) is not None
        or fal_ai_passthrough_bills_from_result(endpoint)
        or fal_ai_passthrough_cost(endpoint, body) is not None
    )


def _build(incoming: IncomingRequest) -> BuiltRequest | Refused:
    target: Final = fal_ai_target(incoming.endpoint)
    if incoming.api_key is None:
        return Refused(
            401, "FAL_AI_API_KEY is not set and no fal_ai pass-through deployment credentials are configured"
        )
    endpoint: Final = _endpoint_sent(target)
    if not _has_price(endpoint, incoming.body):
        return Refused(
            400,
            f"fal_ai/{endpoint} has no pricing entry for this request; "
            "only priced Fal requests can be submitted through /fal_ai",
        )
    return BuiltRequest(url=target, headers=fal_ai_key_headers(incoming.api_key), stream=False)


FAL_AI: Final = ProviderPassThrough(provider=LlmProviders.FAL_AI, models=(), build=_build, bills=(Reads(fal_ai_bill),))
