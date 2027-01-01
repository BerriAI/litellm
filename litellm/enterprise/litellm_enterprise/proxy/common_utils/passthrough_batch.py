"""What CheckBatchCost needs to bill an OpenAI or Azure batch created through a pass-through route, which no router
deployment owns: the credentials that route sends upstream, and whether its cost can be settled."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from pydantic import TypeAdapter

import litellm
from litellm.exceptions import ModelNotMappedError
from litellm.proxy.pass_through_endpoints.managed_id_codec import ManagedIdPayload
from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import Usage

if TYPE_CHECKING:
    from litellm.batches.batch_utils import BatchCostUsageResult
    from litellm.router import Router
    from litellm.types.utils import LiteLLMBatch, ModelInfo

PassthroughBatchProvider = Literal["openai", "azure"]
_USAGE_BY_MODEL: Final[TypeAdapter[Mapping[str, Usage | None]]] = TypeAdapter(Mapping[str, Usage | None])
_KINDS_THE_TOTAL_OMITS: Final = ("cache_creation", "audio", "image", "video")
_CONTEXT_TIER: Final = re.compile(r"_above_(\d+)(k?)_tokens")


@dataclass(frozen=True, slots=True)
class PassthroughBatchAccess:
    provider: PassthroughBatchProvider
    api_key: str
    api_base: str

    @property
    def credentials(self) -> Mapping[str, str]:
        return MappingProxyType({"api_key": self.api_key, "api_base": self.api_base})


@dataclass(frozen=True, slots=True)
class UnsettledCost:
    reason: str


async def passthrough_batch_access(managed_id: ManagedIdPayload) -> PassthroughBatchAccess | None:
    match managed_id.provider:
        case "openai":
            return await _openai_access()
        case "azure":
            return _azure_access()
        case _:
            return None


async def _openai_access() -> PassthroughBatchAccess | None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        openai_passthrough_base_url,
        openai_passthrough_credential,
    )

    base_url: Final = openai_passthrough_base_url()
    api_key: Final = await openai_passthrough_credential(base_url)
    if api_key is None:
        return None
    return PassthroughBatchAccess(
        provider="openai", api_key=api_key, api_base=f"{base_url.rstrip('/').removesuffix('/v1')}/v1"
    )


def _azure_access() -> PassthroughBatchAccess | None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import passthrough_endpoint_router

    api_base: Final = get_secret_str("AZURE_API_BASE")
    api_key: Final = passthrough_endpoint_router.get_credentials(custom_llm_provider="azure", region_name=None)
    if api_base is None or api_key is None:
        return None
    return PassthroughBatchAccess(provider="azure", api_key=api_key, api_base=api_base)


def deployment_pricing(access: PassthroughBatchAccess, model: str | None, llm_router: Router) -> ModelInfo | None:
    """The custom rates other OpenAI pass-through calls to this model are billed at, if a deployment sets any."""
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info

    if access.provider != "openai" or model is None:
        return None
    deployment_id: Final = PassthroughEndpointRouter(lambda: llm_router).get_openai_pricing_deployment_id(
        model=model, called_url=f"{access.api_base}/batches"
    )
    deployment: Final = llm_router.registry().deployment(deployment_id) if deployment_id is not None else None
    if deployment is None:
        return None
    return batch_pricing_model_info(
        model_id=deployment_id,
        deployment_model=deployment.litellm_params.model,
        base_model=(deployment.litellm_params.model_extra or {}).get("base_model"),
        custom_llm_provider=deployment.litellm_params.custom_llm_provider,
    )


def _published_prices(model: str, provider: PassthroughBatchProvider) -> Mapping[str, object] | None:
    """The prices litellm has for a model. One a deployment only names, without a price, has none and is not free."""
    try:
        prices: Final = litellm.utils.get_model_info_helper(
            model=model, custom_llm_provider=provider, preserve_unset_costs=True
        )
    except ModelNotMappedError:
        return None
    return prices if any("cost" in name and value is not None for name, value in prices.items()) else None


def _paid_rates(prices: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(name for name, value in prices.items() if "cost" in name and value)


def _why_the_total_cannot_settle_the_cost(
    batch: LiteLLMBatch, usage: Usage, prices: Mapping[str, object]
) -> str | None:
    rates: Final = _paid_rates(prices)
    unreported: Final = tuple(kind for kind in _KINDS_THE_TOTAL_OMITS if any(kind in rate for rate in rates))
    if unreported:
        return f"the model prices {', '.join(unreported)} tokens separately and the batch total leaves them out"
    if batch.request_counts is not None and batch.request_counts.total == 1:
        return None
    lowest_tier: Final = min(
        (int(tier[1]) * (1000 if tier[2] else 1) for rate in rates if (tier := _CONTEXT_TIER.search(rate))),
        default=None,
    )
    if lowest_tier is None or usage.prompt_tokens <= lowest_tier:
        return None
    return f"requests above {lowest_tier} input tokens cost more and the batch total does not say how many there were"


def cost_of_reported_usage(
    batch: LiteLLMBatch, provider: PassthroughBatchProvider, custom_prices: ModelInfo | None
) -> BatchCostUsageResult | UnsettledCost:
    """The cost of the usage the provider reported for a whole batch whose output file is gone. The total is priced only
    when it leads to one cost however the requests split it, and never by guessing what each request used."""
    from litellm.batches.batch_utils import batch_cost_and_usage

    if batch.usage is None or batch.usage.total_tokens == 0 or batch.model is None:
        return UnsettledCost("the provider reported no usage and model for it")
    prices: Final = custom_prices or _published_prices(batch.model, provider)
    unsettled: Final = _why_the_total_cannot_settle_the_cost(batch, batch.usage, prices) if prices is not None else None
    if unsettled is not None:
        return UnsettledCost(f"{unsettled}, reported usage: {batch.usage.model_dump(exclude_none=True)}")
    total: Final = batch_cost_and_usage(
        ({"response": {"status_code": 200, "body": {"model": batch.model, "usage": batch.usage.model_dump()}}},),
        custom_llm_provider=provider,
        model_name=batch.model,
        model_info=custom_prices,
    )
    if batch.request_counts is None:
        return total
    return replace(
        total, successful_requests=batch.request_counts.completed, failed_requests=batch.request_counts.failed
    )


def _is_priced(usage: Usage | None, prices: Mapping[str, object] | None) -> bool:
    if prices is None:
        return False
    rates: Final = _paid_rates(prices)
    return not rates or (usage is not None and any("token" in rate for rate in rates))


def why_not_priced(
    result: BatchCostUsageResult, provider: PassthroughBatchProvider, custom_prices: ModelInfo | None
) -> str | None:
    """Why a priced batch cannot be billed, if it cannot. The pricer counts a response it has no price for as free."""
    used: Final = _USAGE_BY_MODEL.validate_python(result.usage.model_dump()["batch_usage_by_model"])
    if result.successful_requests > 0 and not used:
        return "none of its responses could be read"
    unpriced: Final = tuple(
        model
        for model, usage in used.items()
        if not _is_priced(usage, custom_prices or _published_prices(model, provider))
    )
    return f"litellm has no {provider} price for the usage of {', '.join(unpriced)}" if unpriced else None
