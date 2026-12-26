"""The one path a declared provider's request takes: build it, check the body about to be sent, send it."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from itertools import chain, islice
from typing import Final

import httpx
from fastapi import HTTPException, Request, Response

from litellm._logging import verbose_proxy_logger
from litellm.constants import EMPTY_MAPPING
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import get_model_from_request, get_request_route
from litellm.proxy.auth.requested_model import EACH, MAX_LOGGED_MODELS, LoggedModel, model_names, models_named_at
from litellm.proxy.common_utils.http_parsing_utils import (
    read_request_body,  # pyright: ignore[reportUnknownVariableType]  # returns a bare dict, narrowed at the call
    safe_get_request_parsed_body,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    HttpPassThroughEndpointHelpers,
    create_pass_through_route,
)
from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
from litellm.proxy.pass_through_endpoints.provider_bills import Reads
from litellm.types.utils import LlmProviders


@dataclass(frozen=True, slots=True)
class IncomingRequest:
    endpoint: str
    """The path after the route's prefix."""
    api_key: str | None = field(repr=False)
    """The provider's key, which the proxy holds."""
    body: Mapping[str, object] = field(repr=False)
    """What the caller submitted, which can still change before it is sent."""


@dataclass(frozen=True, slots=True)
class BuiltRequest:
    url: httpx.URL
    headers: Mapping[str, str] = field(repr=False)
    stream: bool


@dataclass(frozen=True, slots=True)
class Refused:
    status_code: int
    detail: str


@dataclass(frozen=True, slots=True)
class InBody:
    path: str
    """Dotted keys to a model in the request body, where one ``*`` stands for every entry of a list."""


@dataclass(frozen=True, slots=True)
class ProviderPassThrough:
    provider: LlmProviders
    """Whose key the proxy sends, and whose rules price and log the request."""
    models: tuple[InBody, ...]
    """Where the provider reads a model from the request."""
    build: Callable[[IncomingRequest], BuiltRequest | Refused]
    bills: tuple[Reads, ...]
    """What reads the price of a reply. The first that reads its path does."""


async def check_and_send(
    entry: ProviderPassThrough,
    endpoint: str,
    credentials: PassthroughEndpointRouter,
    request: Request,
    fastapi_response: Response,
    caller: UserAPIKeyAuth,
) -> object:
    api_key: Final = credentials.get_credentials(custom_llm_provider=entry.provider.value, region_name=None)
    body: Final = as_str_mapping(await read_request_body(request)) or EMPTY_MAPPING
    built: Final = entry.build(IncomingRequest(endpoint=endpoint, api_key=api_key, body=body))
    if isinstance(built, Refused):
        raise HTTPException(status_code=built.status_code, detail=built.detail)
    send: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(built.url),
        custom_headers=built.headers,
        custom_llm_provider=entry.provider.value,
        is_streaming_request=built.stream,
        sent_models=partial(_models_auth_did_not_read, entry, _models_auth_read(request, caller)),
    )
    return await send(request, fastapi_response, caller)


def url_under(base: str, endpoint: str) -> httpx.URL:
    """``endpoint`` on the provider at ``base``, whose own path it cannot climb out of."""
    base_url: Final = httpx.URL(base)
    path: Final = httpx.URL(endpoint).path
    return base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(
            base_url, path if path.startswith("/") else f"/{path}"
        )
    )


def _models_auth_read(request: Request, caller: UserAPIKeyAuth) -> frozenset[str]:
    from litellm.proxy.proxy_server import llm_router  # noqa: PLC0415  # runtime global, set after load

    try:
        return frozenset(
            model_names(
                get_model_from_request(
                    request_data=safe_get_request_parsed_body(request) or EMPTY_MAPPING,
                    route=get_request_route(request),
                    request_headers=request.headers,
                    request_query_params=request.query_params,
                    llm_router=llm_router,
                    request=request,
                    team_id=caller.team_id,
                )
            )
        )
    except Exception as e:  # noqa: BLE001  # the check only logs, so it must never fail the request
        verbose_proxy_logger.debug("Could not read the models auth checked: %s", type(e).__name__)
        return frozenset()


def _models_auth_did_not_read(
    entry: ProviderPassThrough, read_at_auth: frozenset[str], _route: str, body: Mapping[str, object]
) -> tuple[LoggedModel, ...]:
    paths: Final = (tuple(model.path.split(".")) for model in entry.models)
    places: Final = chain.from_iterable((path, (*path, EACH)) for path in paths)
    named: Final = chain.from_iterable(models_named_at(entry.provider, place, body) for place in places)
    unread: Final = (model for model in dict.fromkeys(named) if not read_at_auth.issuperset(model_names(model.name)))
    return tuple(islice(unread, MAX_LOGGED_MODELS))
