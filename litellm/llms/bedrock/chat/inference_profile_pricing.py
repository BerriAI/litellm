import re
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass
from typing import Final, Protocol, TypeVar

from litellm.cost.shared.model_resolution import (
    cached_cost_map_key,
    cost_map_key_prices_anything,
    raw_cost_map_entry,
)
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.stream_ttft_timeout import stream_ttft_seconds
from litellm.llms.bedrock.application_inference_profile import (
    FoundationModelFound,
    afoundation_model_behind_profile,
    foundation_model_behind_profile,
    profile_lookup_params,
    settled_foundation_model,
)
from litellm.llms.bedrock.common_utils import BedrockModelInfo, strip_bedrock_routing_prefix
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.utils import LlmProviders

INFERENCE_PROFILE_CALL_WAIT_SECONDS: Final = 1.0

_APPLICATION_PROFILE_ARN: Final = re.compile(
    r"(?:\A|/)(?P<arn>arn:aws(?:-[a-z0-9-]+)?:bedrock:(?P<region>[a-z0-9-]+):[0-9]{12}:"
    r"application-inference-profile/[a-z0-9]+)\Z"
)
_FOUNDATION_MODEL_ARN: Final = re.compile(
    r"\Aarn:aws(?:-[a-z0-9-]+)?:bedrock:(?P<region>[a-z0-9-]*):[0-9]*:foundation-model/(?P<model_id>[^/]+)\Z"
)
_GEO_BY_REGION_PREFIX: Final = (("us-gov-", "us-gov"), ("us-", "us"), ("eu-", "eu"), ("ca-", "ca"), ("ap-", "apac"))
_JAPAN_REGIONS: Final = frozenset({"ap-northeast-1", "ap-northeast-3"})
_AUSTRALIA_REGIONS: Final = frozenset({"ap-southeast-2", "ap-southeast-4"})

_Dispatched = TypeVar("_Dispatched")


class PricedLogging(Protocol):
    def price_as_base_model(self, base_model: str) -> None: ...


def _region_geo(region: str) -> str:
    return next((geo for prefix, geo in _GEO_BY_REGION_PREFIX if region.startswith(prefix)), "global")


def _geo_prefixes(regions: frozenset[str]) -> tuple[str, ...]:
    geos: Final = frozenset(_region_geo(region) for region in regions)
    geo: Final = next(iter(geos)) if len(geos) == 1 else "global"
    if geo != "apac":
        return (geo,)
    japan: Final = ("jp",) if regions <= _JAPAN_REGIONS else ()
    australia: Final = ("au",) if regions <= _AUSTRALIA_REGIONS else ()
    return (*japan, *australia, "apac")


def _priced_model_id(model_id: str, regions: frozenset[str]) -> str:
    if len(regions) == 1 and "" not in regions:
        return model_id
    geo_ids: Final = (f"{geo}.{model_id}" for geo in _geo_prefixes(regions))
    return next((geo_id for geo_id in geo_ids if raw_cost_map_entry(geo_id) is not None), model_id)


def priced_profile_model(found: FoundationModelFound | None) -> str | None:
    if found is None:
        return None
    foundation_models: Final = tuple(_FOUNDATION_MODEL_ARN.match(arn) for arn in found.model_arns)
    matched: Final = tuple(match for match in foundation_models if match is not None)
    model_ids: Final = frozenset(match["model_id"] for match in matched)
    if len(matched) != len(foundation_models) or len(model_ids) != 1:
        return None
    return _priced_model_id(next(iter(model_ids)), frozenset(match["region"] for match in matched))


@dataclass(frozen=True, slots=True)
class ApplicationProfilePricing:
    arn: str
    lookup_params: Mapping[str, object]
    client: HTTPHandler | None
    rate_key: str | None
    wait_seconds: float

    def _model_id(self) -> str | None:
        return self.rate_key or priced_profile_model(
            foundation_model_behind_profile(
                self.arn, self.lookup_params, wait_seconds=self.wait_seconds, client=self.client
            )
        )

    async def amodel_id(self) -> str | None:
        return self.rate_key or priced_profile_model(
            await afoundation_model_behind_profile(
                self.arn, self.lookup_params, wait_seconds=self.wait_seconds, client=self.client
            )
        )

    def settled_model_id(self) -> str | None:
        return self.rate_key or priced_profile_model(settled_foundation_model(self.arn, self.lookup_params))

    def price(self, logging: PricedLogging) -> None:
        model_id: Final = self._model_id()
        if model_id is not None:
            logging.price_as_base_model(model_id)

    def price_if_settled(self, logging: PricedLogging, response: _Dispatched) -> _Dispatched:
        model_id: Final = self.settled_model_id()
        if model_id is not None:
            logging.price_as_base_model(model_id)
        return response

    async def price_around(
        self, logging: PricedLogging, dispatched: Coroutine[object, object, _Dispatched]
    ) -> _Dispatched:
        try:
            model_id: Final = await self.amodel_id()
        except BaseException:
            dispatched.close()
            raise
        if model_id is not None:
            logging.price_as_base_model(model_id)
        return self.price_if_settled(logging, await dispatched)


def _invoked_profile_arn(model: str, invoked_model_id: object) -> re.Match[str] | None:
    invoked: Final = model if invoked_model_id is None else invoked_model_id
    return _APPLICATION_PROFILE_ARN.search(invoked) if isinstance(invoked, str) else None


def waits_for_profile_lookup(stream: object, call_kwargs: Mapping[str, object]) -> bool:
    configured_first_output_deadline: Final = (
        stream_ttft_seconds(call_kwargs.get("stream_ttft_timeout")) is not None
        and call_kwargs.get("client_side_stream_ttft_timeout") is not True
    )
    return not (bool(stream) and configured_first_output_deadline)


def application_profile_pricing(
    model: str,
    request_params: Mapping[str, object],
    litellm_params: Mapping[str, object],
    api_key: str | None,
    api_base: str | None,
    client: HTTPHandler | AsyncHTTPHandler | None,
    waits_for_lookup: bool = True,
) -> ApplicationProfilePricing | None:
    invoked_model_id: Final = request_params.get("model_id")
    match: Final = _invoked_profile_arn(model, invoked_model_id)
    if match is None:
        return None
    model_rate_key: Final = _rate_key((model, strip_bedrock_routing_prefix(model)))
    if model_rate_key is not None and invoked_model_id is not None:
        return None
    arn: Final = match["arn"]
    return ApplicationProfilePricing(
        arn=arn,
        lookup_params=profile_lookup_params(litellm_params, request_params, api_key, api_base),
        client=client if isinstance(client, HTTPHandler) else None,
        rate_key=model_rate_key or _rate_key((arn, f"bedrock/{arn}", f"bedrock/converse/{arn}")),
        wait_seconds=INFERENCE_PROFILE_CALL_WAIT_SECONDS if waits_for_lookup else 0.0,
    )


def _rate_key(names: tuple[str, ...]) -> str | None:
    keys: Final = (cached_cost_map_key(name, LlmProviders.BEDROCK.value) for name in dict.fromkeys(names))
    return next((key for key in keys if key is not None and cost_map_key_prices_anything(key)), None)


def priced_by_profile(model: str, invoked_model_id: object) -> bool:
    return (
        BedrockModelInfo.get_bedrock_route(model) in ("invoke", "converse")
        and _invoked_profile_arn(model, invoked_model_id) is not None
    )


def request_profile_pricing(
    model: str, provider: str | None, request: Mapping[str, object]
) -> ApplicationProfilePricing | None:
    if provider != LlmProviders.BEDROCK.value or not priced_by_profile(model, request.get("model_id")):
        return None
    client: Final = request.get("client")
    return application_profile_pricing(
        model,
        request,
        request,
        optional_str(request.get("api_key")),
        optional_str(request.get("api_base")),
        client if isinstance(client, HTTPHandler) else None,
        waits_for_lookup=waits_for_profile_lookup(request.get("stream"), request),
    )
